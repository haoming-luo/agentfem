from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import (
    checkpointing,
    constitutive,
    fields,
    histories,
    materials,
    mesh,
    models,
    studies,
    time,
)


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires distributed state")
def test_partial_operator_alias_and_load_rejection_are_collective():
    from dolfinx import fem
    from agentfem import operators

    comm = MPI.COMM_WORLD
    d = mesh.rectangle((0., 0.), (1., 1.), (4, 4), comm=comm)
    model = models.create(study=studies.transient_heat_transfer(dimension=2), mesh=d)
    T = model.field(fields.temperature(d, value=300.))
    model.material(constitutive.thermoelastic(
        young=1.e9, poisson=.3, thermal_expansion=1.e-5, density=1.,
        specific_heat=2., conductivity=1., reference_temperature=300.))
    reject = False

    def heat(t):
        if reject and t > 0. and comm.rank == 0:
            raise ValueError("rank-local heat input")
        return 1.

    source = model.heat_source(8., amplitude=heat)
    # Same physical value, but only one partition shares the actual coefficient.
    k = source.scale if comm.rank == 0 else fem.Constant(d, 1.)
    opts = dict(target=T, dt=.1, steps=2, progress=False, K=operators.conduction_operator(T, k))
    with pytest.raises(ValueError, match="AFM-TRANSIENT-OPERATOR-002"):
        model.step(**opts, operator_policy="reuse")
    step = model.step(**opts)
    assert step.operator_lifecycle_summary()["selected_policy"] == "refresh_each_step"
    reject = True
    with pytest.raises(RuntimeError, match="rank-local heat input"):
        step.run()
    assert not step.completed_steps
    np.testing.assert_array_equal(T.value.x.array, 300.)
    reject = False
    step.run()
    np.testing.assert_allclose(T.value.x.array, 300.8, rtol=0., atol=1.e-10)


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires distributed state")
def test_distributed_wave_restart_with_declared_cg(tmp_path):
    """Separate checkpoint identity from parallel direct factorization order."""
    from agentfem import problems, solvers
    from validation.portability import second_order as wave

    comm = MPI.COMM_WORLD
    root = Path(comm.bcast(str(tmp_path) if not comm.rank else None, root=0))

    def make():
        system, w, load, profile, measure = wave.build(32)
        # The effective operator of this particular problem is SPD.
        solver = solvers.LinearSolverOptions(
            ksp_type="cg", pc_type="jacobi", rtol=1e-14, atol=1e-16, max_it=200)
        step = problems.second_order_transient_run(
            system, current=w, initial_velocity=lambda x: .6*wave.profile(x),
            dt=wave.T/100, steps=100, solver_options=solver, progress=False,
            update_load=time.input_update(load, effects="rhs", identity={"damping": .35}))
        return step, (profile, measure, wave.reference_amplitude(w))

    full, _ = make()
    full.run(until_step=37)
    path = full.save_checkpoint(root / "wave")
    resumed, reference = make()
    resumed.load_checkpoint(path)

    def maximum_difference():
        errors = [np.max(np.abs(getattr(full.state, key).value.x.array
                                - getattr(resumed.state, key).value.x.array), initial=0.)
                  for key in "uva"]
        local = float(max(errors)) if np.isfinite(errors).all() else float("inf")
        return comm.allreduce(local, op=MPI.MAX)

    assert maximum_difference() == 0.
    restored = wave.errors(resumed.state, 37*full.dt, *reference)
    full.run()
    result = resumed.solve_result()
    end = wave.errors(resumed.state, wave.T, *reference)
    claims = wave.field_claims(restored, end, first="restored")
    result.verify("release", claims=claims).require("verified")
    assert maximum_difference() <= 1e-12
    assert resumed.accepted_times == full.accepted_times
    assert len(resumed.history_records) == len(full.history_records) == 101
    for left, right in zip(full.history_records, resumed.history_records, strict=True):
        assert left == pytest.approx(right, abs=1e-12, rel=0)


def _distributed_state_dependent_heat_step(*, operator_policy="auto"):
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.25),
        (4, 2),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    model = models.create(
        study=studies.transient_heat_transfer(dimension=2),
        mesh=domain,
    )
    temperature = model.field(fields.temperature(domain, value=300.0))
    model.material(
        constitutive.temperature_dependent_thermoelastic(
            young=1.0e9,
            poisson=0.3,
            density=1.0,
            thermal_expansion=1.0e-5,
            conductivity=materials.temperature_property(
                [300.0, 400.0], [1.0, 2.0], extrapolation="constant"
            ),
            specific_heat=materials.temperature_property(
                [300.0, 400.0], [1.0, 3.0], extrapolation="constant"
            ),
            reference_temperature=300.0,
        )
    )
    model.heat_source(150.0)
    return model.step(
        target=temperature,
        dt=1.0,
        steps=1,
        progress=False,
        operator_policy=operator_policy,
    )


def _distributed_heat_step(*, checkpoint=None, update_load=None):
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.25),
        (4, 2),
        comm=MPI.COMM_WORLD,
        cell_type="triangle",
    )
    model = models.create(
        study=studies.transient_heat_transfer(dimension=2),
        mesh=domain,
    )
    temperature = model.field(fields.temperature(domain, value=400.0))
    model.material(
        constitutive.thermoelastic(
            young=1.0e9,
            poisson=0.3,
            density=1000.0,
            thermal_expansion=1.0e-5,
            conductivity=10.0,
            specific_heat=500.0,
            reference_temperature=300.0,
        )
    )
    model.convection(
        on=mesh.face(domain, axis="x", value=1.0, name="right", tag=1),
        coefficient=25.0,
        ambient_temperature=300.0,
    )
    return model.step(
        target=temperature,
        dt=0.5,
        steps=3,
        progress=False,
        checkpoint=checkpoint,
        update_load=update_load,
    )


def _checked_shards(path):
    """Check correspondence, not just the number of rank files."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["rank_count"] == MPI.COMM_WORLD.size
    shards = manifest["shards"]
    files = {path.parent / item["path"] for item in shards}
    assert len(files) == len(shards) == MPI.COMM_WORLD.size
    assert all(item["sha256"] for item in shards)
    assert all(file.is_file() for file in files)
    return files


def test_distributed_checkpoint_policy_writes_cadence_and_final(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed checkpoint cadence requires at least two MPI ranks")

    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    policy = checkpointing.every(2, directory=Path(root) / "automatic")
    step = _distributed_heat_step(checkpoint=policy)

    step.run()

    assert [item.coordinate_value for item in step.checkpoints] == [1.0, 1.5]
    if MPI.COMM_WORLD.rank == 0:
        for record in step.checkpoints:
            _checked_shards(record.path)


def test_distributed_heat_capture_uses_one_physical_time_contract_per_rank():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed field-history capture requires at least two MPI ranks")

    step = _distributed_heat_step()
    history = step.capture_history(name="temperature", unit="K")

    step.run()

    assert history.times == pytest.approx((0.0, 0.5, 1.0, 1.5))
    assert history.frame_count == 4
    assert np.all(np.isfinite(history.sample(0.75)))
    frame_counts = MPI.COMM_WORLD.allgather(history.frame_count)
    assert frame_counts == [4] * MPI.COMM_WORLD.size


def test_state_dependent_heat_conserves_enthalpy_across_two_ranks():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed nonlinear heat transfer requires two MPI ranks")

    step = _distributed_state_dependent_heat_step()
    step.run()

    expected = 300.0 + (-1.0 + np.sqrt(7.0)) / 0.02
    np.testing.assert_allclose(step.current.x.array, expected, rtol=2.0e-8)
    assert step.problem.last_solve_info.converged
    lifecycle = step.operator_lifecycle_summary()
    assert lifecycle["selected_policy"] == "refresh_each_step"
    assert lifecycle["selection_reason"] == (
        "nonlinear residual requires per-step assembly"
    )
    assert lifecycle["matrix_reused"] is False
    assert step.history_records[-1]["thermal_content"] == pytest.approx(37.5)
    assert step.history_records[-1]["heat_balance_residual"] == pytest.approx(
        0.0, abs=2.0e-8
    )


def test_state_dependent_heat_rejects_linear_operator_reuse():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed nonlinear heat transfer requires two MPI ranks")

    with pytest.raises(ValueError, match="AFM-TRANSIENT-OPERATOR-003"):
        _distributed_state_dependent_heat_step(operator_policy="reuse")


def test_distributed_temperature_history_has_portable_archive(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("portable field-history evidence requires at least two MPI ranks")

    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    step = _distributed_heat_step()
    history = step.capture_history(name="temperature", unit="K")
    step.run()
    archive = history.save(Path(root) / "temperature_history")

    receiving_step = _distributed_heat_step()
    restored = histories.FieldHistory.load(
        archive,
        source=receiving_step.current,
    )

    np.testing.assert_allclose(restored.sample(0.75), history.sample(0.75))
    assert restored.portable_identity() == history.portable_identity()
    if MPI.COMM_WORLD.rank == 0:
        with np.load(archive, allow_pickle=False) as payload:
            assert str(payload["schema"]) == "agentfem.field-history.v2"
            assert payload["snapshots"].shape[0] == 4


def test_distributed_checkpoint_retention_removes_complete_old_generations(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed checkpoint retention requires at least two MPI ranks")

    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    directory = Path(root) / "retained"
    policy = checkpointing.every(1, directory=directory, keep_last=1)
    step = _distributed_heat_step(checkpoint=policy)

    step.run()

    assert len(step.checkpoints) == 1
    assert step.checkpoints[0].coordinate_value == pytest.approx(1.5)
    if MPI.COMM_WORLD.rank == 0:
        assert len(tuple(directory.glob("*.checkpoint.json"))) == 1
        assert set(directory.glob("*.rank-*.npz")) == _checked_shards(step.checkpoints[0].path)


def test_partition_bound_transient_checkpoint_restarts_collectively(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed transient restart requires at least two MPI ranks")

    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    reference = _distributed_heat_step()
    reference.run()

    partial = _distributed_heat_step()
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(Path(root) / "distributed_heat")
    restarted = _distributed_heat_step()
    restarted.load_checkpoint(checkpoint)
    restarted.run()

    np.testing.assert_allclose(
        restarted.current.x.array,
        reference.current.x.array,
    )
    assert restarted.completed_steps == 3
    assert len(restarted.history_records) == 4
    if MPI.COMM_WORLD.rank == 0:
        assert checkpoint.is_file()
        assert set(Path(root).glob("distributed_heat.*.rank-*.npz")) == _checked_shards(checkpoint)


def test_transient_checkpoint_rejects_rank_divergent_time_identity(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed time-input identity requires at least two ranks")

    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    update = time.input_update(
        lambda _time: None,
        effects="rhs",
        name="rank_dependent_force",
        identity={"rank": MPI.COMM_WORLD.rank},
    )
    partial = _distributed_heat_step(update_load=update)
    partial.run(until_step=1)

    with pytest.raises(RuntimeError, match="differs across MPI ranks"):
        partial.save_checkpoint(Path(root) / "divergent-time-input")
    assert not (Path(root) / "divergent-time-input.checkpoint.json").exists()


def test_transient_checkpoint_reports_one_missing_rank_shard_collectively(tmp_path):
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed transient restart requires at least two MPI ranks")

    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    partial = _distributed_heat_step()
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(Path(root) / "missing_shard")
    if MPI.COMM_WORLD.rank == 0:
        manifest = json.loads(checkpoint.read_text(encoding="utf-8"))
        (Path(root) / manifest["shards"][1]["path"]).unlink()
    MPI.COMM_WORLD.barrier()

    restarted = _distributed_heat_step()
    with pytest.raises(RuntimeError, match="rank 1"):
        restarted.load_checkpoint(checkpoint)
