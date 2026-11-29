# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import pytest
import ufl
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI

from agentfem import amplitudes, constraints, constitutive, fields, mesh
from agentfem.time.thermoelastic import _ThermoelasticStep


def make_step(
    *, cells="tetrahedron", alpha=0.002, dilation_rate=None, temperature_rate=None
):
    domain = mesh.cuboid(
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 3.0),
        (2, 2, 2),
        cell_type=cells,
        comm=MPI.COMM_WORLD,
    )
    u, theta = fields.displacement(domain), fields.temperature(domain, value=0.0)
    material = constitutive.thermoelastic(
        young=1000.0,
        poisson=0.25,
        density=1.0,
        specific_heat=100.0,
        conductivity=1.0,
        thermal_expansion=alpha,
        reference_temperature=300.0,
    )
    bcs = []
    for axis in range(3):
        facets = dmesh.locate_entities_boundary(
            domain, 2, lambda x, axis=axis: np.isclose(x[axis], 0.0)
        )
        dofs = fem.locate_dofs_topological(u.space.sub(axis), 2, facets)
        bcs.append(fem.dirichletbc(0.0, dofs, u.space.sub(axis)))
        if dilation_rate is not None:
            length = (2.0, 1.0, 3.0)[axis]
            bcs.append(
                constraints.time_dependent_component_dirichlet(
                    u,
                    axis,
                    marker=lambda x, axis=axis, length=length: np.isclose(
                        x[axis], length
                    ),
                    amplitude=amplitudes.ramp(end_value=dilation_rate * length),
                    name=f"motion_{axis}",
                )
            )
    thermal_bcs = []
    if temperature_rate is not None:
        thermal_bcs.append(
            constraints.time_dependent_scalar_dirichlet(
                theta,
                marker=lambda x: np.any(
                    np.isclose(x, 0.0)
                    | np.isclose(x, np.array([2.0, 1.0, 3.0])[:, None]),
                    axis=0,
                ),
                amplitude=amplitudes.ramp(end_value=temperature_rate),
                name="boundary_temperature",
            )
        )
    return _ThermoelasticStep(
        u,
        theta,
        material=material,
        dt=0.1,
        steps=3,
        mechanical_bcs=bcs,
        thermal_bcs=thermal_bcs,
        heat_load=fem.Constant(domain, 10.0) * theta.test * ufl.dx,
        input_identity={
            "geometry": [2, 1, 3],
            "source": 10,
            "boundaries": "lower-face rollers, insulated",
            "initial": "zero",
            "dilation_rate": dilation_rate,
            "temperature_rate": temperature_rate,
        },
    )


@pytest.mark.parametrize("cells", ["tetrahedron", "hexahedron"])
def test_geometry_independent_procedure_matches_closed_form(cells):
    with make_step(cells=cells) as step:
        step.run()
        bulk = 1000 / (3 * (1 - 2 * 0.25))
        expected = 10 * 0.3 / (100 + 9 * bulk * 0.002**2 * 300)
        np.testing.assert_allclose(step.theta.value.x.array, expected, atol=2e-10)
        np.testing.assert_allclose(
            step.u.value.x.array.reshape(-1, 3),
            0.002 * expected * step.u.space.tabulate_dof_coordinates(),
            atol=2e-12,
        )
        result = step.result()
        assert set(result.metadata["matrix_assemblies"].values()) == {1}
        assert not hasattr(step, "reference")
        assert step.completed_steps == 3
        assert max(item["quadratic_balance_absolute"] for item in step.history) < 1e-10
        assert (
            max(item["linearized_heat_balance_absolute"] for item in step.history)
            < 2e-8
        )
        with pytest.raises(RuntimeError, match="AFM-COUPLING-004"):
            step.advance()


def test_procedure_rejects_without_advancing_or_polluting_accepted_state():
    with make_step() as step:
        step.advance()
        snapshots = [
            f.x.array.copy()
            for f in (step.u.value, step.theta.value, step.u_old, step.theta_old)
        ]

        def reject(record):
            record["time"] = -999  # acceptance observer cannot mutate history
            if step.comm.rank == 0:
                raise RuntimeError("injected rejection")

        with pytest.raises(RuntimeError, match="injected rejection"):
            step.advance(acceptance_check=reject)
        assert step.completed_steps == len(step.history) == 1
        for value, snapshot in zip(
            (step.u.value, step.theta.value, step.u_old, step.theta_old), snapshots
        ):
            np.testing.assert_array_equal(value.x.array, snapshot)
        step.run()
        assert step.completed_steps == 3


def test_returned_record_is_not_live_accepted_history():
    with make_step(alpha=0.0) as step:
        record = step.advance()
        record["residuals"].clear()
        assert step.history[0]["residuals"]
        assert step.history[0]["outer_iterations"] == 1


@pytest.mark.parametrize("failure_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("rank_local", [False, True])
def test_energy_commit_failure_restores_joint_accepted_boundary(monkeypatch, failure_type,
                                                               rank_local):
    with make_step() as step, make_step() as reference:
        step.advance()
        reference.run()
        functions = (step.u.value, step.theta.value, step.u_old, step.theta_old,
                     step.energy.old_reaction, step.energy.old_external)
        snapshots = [value.x.array.copy() for value in functions]
        history = json.dumps(step.history, sort_keys=True)
        original = step.energy.commit

        def fail_after_assignment(reaction, external):
            original(reaction, external)
            if not rank_local or step.comm.rank == 0:
                raise failure_type("injected energy commit failure")

        with monkeypatch.context() as patch:
            patch.setattr(step.energy, "commit", fail_after_assignment)
            expected = (RuntimeError if rank_local and step.comm.rank != 0
                        else failure_type)
            with pytest.raises(expected, match="injected energy commit failure"):
                step.advance()
        assert step.completed_steps == 1
        assert json.dumps(step.history, sort_keys=True) == history
        assert not step._active
        for function, snapshot in zip(functions, snapshots):
            np.testing.assert_array_equal(function.x.array, snapshot)
        step.run()
        np.testing.assert_allclose(step.u.value.x.array, reference.u.value.x.array,
                                   atol=1.e-12, rtol=1.e-10)
        np.testing.assert_allclose(step.theta.value.x.array, reference.theta.value.x.array,
                                   atol=1.e-12, rtol=1.e-10)
        assert step.history == reference.history


def test_closed_procedure_cannot_reuse_destroyed_petsc_resources():
    step = make_step()
    step.close()
    step.close()
    with pytest.raises(RuntimeError, match="AFM-COUPLING-004"):
        step.advance()


def test_completion_publishes_only_final_accepted_fields_and_performance(tmp_path):
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "coupled.xdmf"), root=0)
    with make_step() as step:
        step.advance()
        result = step.solve_result(output=path, strict_output=True)
        assert result.metadata["execution_segment"] == {
            "starting_step": 1,
            "ending_step": 3,
        }
        assert result.metadata["output_scope"]["time_series"] is False
        assert result.metadata["output_scope"]["physical_time"] == pytest.approx(0.3)
        assert set(result.fields) == {"Displacement", "TemperatureDeparture"}
        assert result.performance["wall_seconds"] >= 0
        assert Path(path).exists()
        times = [float(node.attrib["Value"]) for node in ET.parse(path).iter("Time")]
        assert times and all(value == pytest.approx(0.3) for value in times)
        count = step.thermal.solve_count
        step.solve_result()
        assert step.thermal.solve_count == count


def test_failed_window_does_not_publish_completion(tmp_path):
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "rejected.xdmf"), root=0)
    with make_step() as step:
        with pytest.raises(RuntimeError, match="AFM-COUPLING-001"):
            step.solve_result(output=path, max_iterations=1)
        assert step.completed_steps == 0
        assert not Path(path).exists()


@pytest.mark.parametrize(
    "kind", ["wrong_space", "unsupported", "nonfinite", "initial_jump"]
)
def test_preflight_rejects_invalid_initial_boundary_without_preparing_solver(
    kind, monkeypatch
):
    from agentfem import solvers

    with make_step() as source:
        thermal_bcs = []
        if kind == "wrong_space":
            thermal_bcs = [
                constraints.time_dependent_component_dirichlet(
                    source.u,
                    0,
                    marker=lambda x: np.isclose(x[0], 0.0),
                    amplitude=amplitudes.ramp(),
                    name="wrong_target",
                )
            ]
        elif kind == "unsupported":
            thermal_bcs = [object()]
        elif kind == "nonfinite":
            if source.comm.rank == 0:
                source.theta.value.x.array[0] = np.nan
        else:
            thermal_bcs = [
                constraints.time_dependent_scalar_dirichlet(
                    source.theta,
                    marker=lambda x: np.isclose(x[0], 0.0),
                    amplitude=amplitudes.ramp(start_value=1.0, end_value=2.0),
                    name="nonzero_initial_temperature",
                )
            ]
            # Constructor rejection must also restore the registered input.
            thermal_bcs[0].constant.value = 7.0

        def unexpected_prepare(*args, **kwargs):
            raise AssertionError("invalid input reached solver preparation")

        monkeypatch.setattr(solvers, "prepare_linear_problem", unexpected_prepare)
        code = "007" if kind in ("wrong_space", "unsupported") else "008"
        with pytest.raises((ValueError, RuntimeError), match=f"AFM-COUPLING-{code}"):
            _ThermoelasticStep(
                source.u,
                source.theta,
                material=source.material,
                dt=0.1,
                steps=1,
                thermal_bcs=thermal_bcs,
            )
        if kind == "initial_jump":
            assert float(thermal_bcs[0].constant.value) == 7.0


def test_joint_procedure_restart_and_corrupt_history_are_atomic(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(str(tmp_path / "coupled"), root=0)
    with make_step() as original, make_step() as restarted:
        original.advance()
        manifest = original.save_checkpoint(path)
        original.run()
        restarted.load_checkpoint(path)
        assert restarted.completed_steps == 1
        restarted.run()
        np.testing.assert_allclose(
            restarted.u.value.x.array, original.u.value.x.array, atol=1e-12
        )
        np.testing.assert_allclose(
            restarted.theta.value.x.array, original.theta.value.x.array, atol=1e-10
        )
        assert restarted.result().metadata["restart_source"]["accepted_step"] == 1
        snapshots = (
            restarted.u.value.x.array.copy(),
            restarted.theta.value.x.array.copy(),
        )
        if comm.rank == 0:
            data = json.loads(Path(manifest).read_text())
            data["history_records"][0]["outer_iterations"] = -1
            Path(manifest).write_text(json.dumps(data))
        comm.barrier()
        with pytest.raises(ValueError, match="AFM-COUPLING-005"):
            restarted.load_checkpoint(path)
        assert restarted.completed_steps == 3
        for f, snapshot in zip((restarted.u.value, restarted.theta.value), snapshots):
            np.testing.assert_array_equal(f.x.array, snapshot)


def test_registered_motion_work_and_boundary_rollback(tmp_path):
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "moving"), root=0)
    rate = 0.0001
    with make_step(dilation_rate=rate) as step:
        previous_reaction = 0.0
        for _ in range(2):
            record = step.advance()
            theta = (10 - 3 * step.blocks.beta * 300 * rate) * step.time / 100
            reaction = 6 * 3 * (2000 * rate * step.time - step.blocks.beta * theta)
            assert record["prescribed_motion_path_work"] == pytest.approx(
                0.5 * (previous_reaction + reaction) * rate * 0.1, abs=1e-11
            )
            assert record["quadratic_balance_absolute"] < 1e-10
            assert record["linearized_heat_balance_absolute"] < 2e-8
            previous_reaction = reaction
        step.save_checkpoint(path)
        accepted = [float(b.constant.value) for b in step._time_boundaries]

        def reject(_):
            if step.comm.rank == 0:
                raise RuntimeError("reject prescribed motion")

        with pytest.raises(RuntimeError, match="reject prescribed motion"):
            step.advance(acceptance_check=reject)
        assert [float(b.constant.value) for b in step._time_boundaries] == accepted
        expected = step.advance()
        with make_step(dilation_rate=rate) as resumed:
            resumed.load_checkpoint(path)
            assert [
                float(b.constant.value) for b in resumed._time_boundaries
            ] == accepted
            actual = resumed.advance()
            assert actual["prescribed_motion_path_work"] == pytest.approx(
                expected["prescribed_motion_path_work"], abs=1e-11
            )


@pytest.mark.parametrize("rate", [-0.2, 0.2])
def test_registered_temperature_boundary_has_signed_heat_reaction(rate):
    with make_step(temperature_rate=rate) as step:
        for _ in range(3):
            record = step.advance()
            assert record["prescribed_temperature_heat_input"] * rate > 0
            assert record["linearized_heat_balance_absolute"] < 2e-8
            assert record["quadratic_balance_absolute"] < 1e-10
