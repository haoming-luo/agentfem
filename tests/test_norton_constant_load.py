# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent constant-load Norton structural reference and recovery."""

import numpy as np
import pytest

from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, units


def make_step(count, coefficient=1.e-4, model_units=None, prescribed=False, activation_time=0.):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    domain = dmesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1)
    model = models.create(study=studies.creep_solid(), mesh=domain, units=model_units)
    u = model.field(fields.displacement(domain))
    material = model.material(constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=coefficient,
        reference_stress=100., stress_exponent=3., activation_time=activation_time))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component, value=0.)
    right = mesh.face(domain, axis="x", value=1., tag=4)
    if prescribed:
        model.fix(u, on=right, component=0, value=.001)
    else:
        model.traction((100., 0., 0.), on=right)
    return model.step(target=u, material=material, duration=2.,
                      incrementation=steps.fixed(count), progress=False,
                      solver_options=solvers.newton(relative_tolerance=1.e-10,
                                                    absolute_tolerance=1.e-9))


def test_minimum_interval_failure_names_accuracy_rejection():
    step = make_step(1)
    step.incrementation = steps.automatic(initial=.1, minimum=.1, maximum=1.,
                                          max_increments=10, max_cutbacks=5)
    step.creep_strain_error_tolerance = 1.e-15
    with pytest.raises(RuntimeError, match="below minimum.*last rejection: creep strain-rate"):
        step.solve()
    assert step.accepted_time == 0.
    np.testing.assert_array_equal(step.state.creep_strain.values, 0.)


@pytest.mark.parametrize("count", [4, 8, 16])
def test_constant_load_exact_strain_and_restart(count, tmp_path):
    full = make_step(count)
    full.solve_result()
    # Independent constant-stress rate: A*(sigma/sref)^n, integrated over 2 s.
    expected = np.diag([2.e-4, -1.e-4, -1.e-4])
    np.testing.assert_allclose(full.state.creep_strain.values,
                              np.broadcast_to(expected, full.state.creep_strain.values.shape),
                              rtol=1.e-8, atol=1.e-12)
    stress = np.diag([100., 0., 0.])
    np.testing.assert_allclose(full.state.stress.values,
                              np.broadcast_to(stress, full.state.stress.values.shape),
                              rtol=0., atol=1.e-7)
    partial = make_step(count)
    partial.solve(until=1.)
    checkpoint = partial.save_checkpoint(tmp_path / "hold.npz")
    resumed = make_step(count)
    resumed.load_checkpoint(checkpoint)
    resumed.solve_result()
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array,
                              rtol=1.e-8, atol=1.e-10)
    np.testing.assert_allclose(resumed.state.creep_strain.values, full.state.creep_strain.values,
                              rtol=1.e-8, atol=1.e-10)
    incompatible = make_step(count, coefficient=2.e-4)
    before = incompatible.state.creep_strain.values.copy()
    with pytest.raises((ValueError, RuntimeError)):
        incompatible.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(incompatible.state.creep_strain.values, before)


@pytest.mark.parametrize("declared", [False, True])
def test_creep_result_preserves_declared_field_units(declared):
    unit_system = units.n_mm_mpa() if declared else None
    result = make_step(4, model_units=unit_system).solve_result()
    assert result.fields["Displacement"].unit == ("mm" if declared else None)
    for name in ("S", "MISES", "S_CELL", "MISES_CELL"):
        assert result.fields[name].unit == (unit_system.stress if declared else None)
    for name in ("CE", "CEEQ", "CE_CELL", "CEEQ_CELL"):
        assert result.fields[name].unit == "1"
    assert result.fields["RF"].unit == (unit_system.force if declared else None)
    assert result.histories["load_amplitude"].unit == "1"
    for name in ("newton_iterations", "increment_size", "maximum_creep_increment",
                 "creep_strain_error_estimate", "maximum_local_iterations"):
        assert result.histories[name].unit == "1"
        assert result.histories[name].abscissa_name == "time"
        assert result.histories[name].abscissa_unit == ("s" if declared else None)
    residual = result.histories["newton_residual"]
    assert residual.unit == (unit_system.force if declared else None)
    assert residual.abscissa_name == "time"
    np.testing.assert_allclose(residual.abscissa, [.5, 1., 1.5, 2.])
    for name in ("elastic_strain_energy", "creep_dissipation", "external_work"):
        assert result.histories[name].unit == (unit_system.energy if declared else None)


def test_generalized_reaction_is_energy_conjugate_to_amplitude():
    unit_system = units.n_mm_mpa()
    step = make_step(8, model_units=unit_system, prescribed=True)
    result = step.solve_result()
    assert result.histories["generalized_reaction"].unit == unit_system.energy
    # Unit loaded area, target displacement .001 mm; stress*area*target is energy.
    expected = float(np.mean(step.state.stress.values[:, 0, 0])) * .001
    assert step.energy_history[-1].generalized_reaction == pytest.approx(expected, rel=1.e-8)


def test_final_field_output_uses_accepted_physical_time(tmp_path):
    import xml.etree.ElementTree as ET

    step = make_step(4)
    path = tmp_path / "results.xdmf"
    result = step.solve_result(output=path, strict_output=True)
    times = [float(item.attrib["Value"]) for item in ET.parse(path).iter("Time")]
    assert times and set(times) == {step.accepted_time}
    assert step.accepted_time == 2.
    assert result.metadata["field_output"]["frame_times"] == [2.]


def test_final_fields_warp_with_cell_stress_and_creep(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = tmp_path / "results.xdmf"
    make_step(4).solve_result(output=path, strict_output=True)
    reader = pv.XdmfReader(path)
    assert reader.time_values == [2.]
    grid = reader.read()
    assert isinstance(grid, pv.UnstructuredGrid)
    assert {"U", "UMAG", "RF"} <= set(grid.point_data)
    expected = {"S_CELL", "CE_CELL", "CEEQ_CELL", "MISES_CELL"}
    assert expected <= set(grid.cell_data)
    original = grid.points.copy()
    warped = grid.warp_by_vector("U", factor=2.)
    assert warped.n_cells == grid.n_cells
    np.testing.assert_array_equal(grid.points, original)
    np.testing.assert_allclose(warped.points, original + 2. * grid.point_data["U"])
    for name in expected:
        np.testing.assert_array_equal(warped.cell_data[name], grid.cell_data[name])


def test_shared_completion_defaults_to_explicit_accepted_time(tmp_path):
    from agentfem import results
    step = make_step(4)
    result = step.solve_result()
    results.complete_result(step, result, output=tmp_path / "again.xdmf", strict_output=True)
    assert result.metadata["field_output"]["frame_times"] == [2.]
    results.complete_result(step, result, output=tmp_path / "explicit.xdmf",
                            time=.75, strict_output=True)
    assert result.metadata["field_output"]["frame_times"] == [.75]


@pytest.mark.parametrize("degree,quadrature", [(1, 2), (2, 4)])
@pytest.mark.parametrize("cell", ["quadrilateral", "hexahedron"])
def test_creep_tensor_elements_choose_full_integration(cell, degree, quadrature):
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    if cell == "quadrilateral":
        domain = dmesh.create_rectangle(MPI.COMM_SELF, ((1., 0.), (2., 1.)),
                                       (1, 1), cell_type=dmesh.CellType.quadrilateral)
        study = studies.creep_solid(dimension=2, assumption="axisymmetric")
    else:
        domain = dmesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1,
                                       cell_type=dmesh.CellType.hexahedron)
        study = studies.creep_solid()
    model = models.create(study=study, mesh=domain)
    u = model.field(fields.displacement(domain, degree=degree))
    material = model.material(constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3.))
    step = model.step(target=u, material=material, duration=1., progress=False)
    assert step.state.degree == quadrature
    if degree == 2:
        with pytest.warns(UserWarning, match="no hourglass stabilization"):
            reduced = model.step(target=u, material=material, duration=1., progress=False,
                                 quadrature_degree=2)
        assert reduced.state.degree == 2


def test_preloaded_relaxation_energy_origin_survives_restart(tmp_path):
    def prepared(count):
        step = make_step(count, prescribed=True, model_units=units.n_mm_mpa())
        step.solution.interpolate(lambda x: np.asarray((.001*x[0], -.0003*x[1], -.0003*x[2])))
        step.solution.x.scatter_forward()
        return step

    residuals = []
    for count in (8, 16):
        step = prepared(count)
        step.solve()
        first, last = step.energy_history[0], step.energy_history[-1]
        assert first.initial_elastic_strain_energy == pytest.approx(.1, rel=1.e-12)
        assert last.external_work == pytest.approx(0., abs=1.e-10)
        assert last.mechanical_energy_residual == pytest.approx(
            .1-last.internal_energy, abs=1.e-10)
        residuals.append(abs(last.mechanical_energy_residual))
    assert residuals[1] < .6*residuals[0]
    partial = prepared(16)
    partial.solve(until=1.)
    saved = partial.save_checkpoint(tmp_path / "preloaded.npz")
    resumed = prepared(16)
    resumed.load_checkpoint(saved)
    result = resumed.solve_result()
    assert result.histories["initial_elastic_strain_energy"].unit == units.n_mm_mpa().energy
    assert resumed.energy_history[-1].mechanical_energy_residual == pytest.approx(
        step.energy_history[-1].mechanical_energy_residual, abs=1.e-10)


def test_legacy_energy_frame_does_not_invent_a_preload_origin():
    from agentfem.mechanics.creep import CreepEnergyFrame

    step = make_step(4)
    step.solve(until=1.)
    legacy = [row.as_dict() for row in step.energy_history]
    for record in legacy:
        record.pop("initial_elastic_strain_energy")
    step.energy_history[:] = [CreepEnergyFrame.from_dict(row) for row in legacy]
    result = step.solve_result()
    assert result.metadata["mechanical_energy_ledger"]["energy_origin"] == "unavailable_in_legacy_checkpoint"
    assert "initial_elastic_strain_energy" not in result.histories
    assert "mechanical_energy_residual" not in result.histories
    assert step.energy_history[-1].mechanical_energy_residual is None


def test_large_accumulated_creep_does_not_set_newton_precision_floor():
    # Deliberately extreme algebraic stress test, not a valid large-strain
    # engineering model. The current elastic strain and new creep increment
    # must remain resolvable despite the old, much larger isochoric offset.
    step = make_step(8)
    old = np.diag([1000., -500., -500.])
    step.state.creep_strain.assign(np.broadcast_to(old, step.state.creep_strain.values.shape))
    step.state.equivalent_creep_strain.assign(np.full_like(
        step.state.equivalent_creep_strain.values, 1000.))
    elastic = np.diag([.0005, -.00015, -.00015])
    step.solution.interpolate(lambda x: (old+elastic) @ x)
    step.solution.x.scatter_forward()
    step.solve()
    np.testing.assert_allclose(step.state.stress.values,
                               np.broadcast_to(np.diag([100., 0., 0.]), step.state.stress.values.shape),
                               atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(step.state.creep_strain.values-old,
                               np.broadcast_to(np.diag([.0002, -.0001, -.0001]), step.state.creep_strain.values.shape),
                               atol=5.e-12, rtol=0.)


def test_editable_case_tracks_coefficient_and_rejects_wrong_reference(tmp_path, monkeypatch):
    from pathlib import Path
    import runpy

    path = Path(__file__).resolve().parents[1] / "examples/norton_constant_load/case.py"
    main = runpy.run_path(str(path))["main"]
    monkeypatch.chdir(tmp_path)
    for rate, axial in ((1.e-4, 2.e-4), (2.e-4, 4.e-4)):
        result = main(coefficient=rate)
        np.testing.assert_allclose(result.quantity("axial_creep_strain"), axial, rtol=1e-8, atol=1e-12)

    # Keep the independent formula; make only the model use yesterday's coefficient.
    original = main.__globals__["make_step"]
    def stale(count, coefficient, **inputs):
        return original(count, 1.e-4, **inputs)
    monkeypatch.setitem(main.__globals__, "make_step", stale)
    with pytest.raises(RuntimeError, match="Norton comparison failed"):
        main(coefficient=2.e-4)
