"""Distributed contracts for stateful inelastic solid mechanics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dolfinx import mesh as dolfinx_mesh
from mpi4py import MPI

from agentfem import (
    amplitudes,
    checkpointing,
    constitutive,
    fields,
    mechanics,
    mesh,
    models,
    results,
    solvers,
    steps,
    studies,
)


def _model_with_regions(*, creep: bool, yielding: bool = False):
    domain = dolfinx_mesh.create_box(
        MPI.COMM_WORLD,
        [np.zeros(3), np.asarray((1.0, 0.2, 0.2))],
        [2, 1, 1],
        cell_type=dolfinx_mesh.CellType.tetrahedron,
    )
    model = models.create(
        study=(studies.creep_solid() if creep else studies.nonlinear_static(
            physics="solid_mechanics", dimension=3
        )),
        mesh=domain,
    )
    displacement = model.field(fields.displacement(domain))
    regions = mesh.partition_cells(
        domain,
        left=lambda x: x[0] <= 0.5,
        right=lambda x: x[0] > 0.5,
    )
    if creep:
        factory = lambda young, coefficient: constitutive.isotropic_power_law(
            young=young,
            poisson=0.3,
            density=1.0,
            coefficient=coefficient,
            stress_exponent=2.0,
            reference_stress=1.0,
        )
        model.material(factory(1000.0, 2.0e-6), region=regions.left)
        model.material(factory(1500.0, 8.0e-6), region=regions.right)
    else:
        factory = lambda young: constitutive.J2LinearIsotropicHardening(
            young=young,
            poisson=0.3,
            yield_stress=(0.4 if yielding else 1.0e6),
            hardening_modulus=100.0,
        )
        model.material(factory(1000.0), region=regions.left)
        model.material(factory(1500.0), region=regions.right)
    model.fix(displacement, on=mesh.face(domain, axis="x", value=0.0), component=0)
    model.fix(displacement, on=mesh.face(domain, axis="y", value=0.0), component=1)
    model.fix(displacement, on=mesh.face(domain, axis="z", value=0.0), component=2)
    model.fix(
        displacement,
        on=mesh.face(domain, axis="x", value=1.0),
        component=0,
        value=0.002,
    )
    return model, displacement


def _distributed_step(model, displacement, *, creep: bool):
    material_type = (
        constitutive.IsotropicPowerLawCreepMaterial
        if creep
        else constitutive.J2LinearIsotropicHardening
    )
    material = constitutive.QuadratureMaterialMap.from_assignments(
        displacement.value.function_space.mesh,
        model.materials,
        material_type=material_type,
    )
    common = dict(
        displacement=displacement,
        material=material,
        external_force=None,
        constraints=model.constraints,
        study=model.study,
        incrementation=steps.fixed(2 if not creep else 1),
        solver_options=solvers.newton(
            maximum_iterations=15,
            line_search="basic",
        ),
        progress=False,
        _experimental_distributed=True,
    )
    return (
        mechanics.implicit_creep_step(duration=0.1, **common)
        if creep
        else mechanics.j2_plasticity_step(**common)
    )


def _owned_state_by_cell(step):
    state = step.state
    cell_map = state.domain.topology.index_map(state.domain.topology.dim)
    owned = int(cell_map.size_local)
    points = len(state.stress.points)
    keys = np.asarray(state.domain.topology.original_cell_index[:owned])
    values = (
        state.equivalent_creep_strain.values
        if hasattr(state, "equivalent_creep_strain")
        else state.equivalent_plastic_strain.values
    ).reshape((-1,))[: owned * points]
    return keys, values.reshape((owned, points))


def test_global_j2_step_consumes_complete_regional_material_map():
    model, displacement = _model_with_regions(creep=False)
    step = _distributed_step(model, displacement, creep=False)
    result = step.solve_result()

    assert step.last_solve_info.completed_step
    assert isinstance(step.material, constitutive.QuadratureMaterialMap)
    assert len(step.material.materials) == 2
    assert result.quantity("maximum_equivalent_plastic_strain") == pytest.approx(0.0)
    assert step.state.summary()["points_global"] > 0


def test_global_creep_step_consumes_complete_regional_material_map():
    model, displacement = _model_with_regions(creep=True)
    step = _distributed_step(model, displacement, creep=True)
    result = step.solve_result()

    assert step.last_solve_info.completed_step
    assert isinstance(step.material, constitutive.QuadratureMaterialMap)
    assert len(step.material.materials) == 2
    assert result.quantity("maximum_equivalent_creep_strain") > 0.0
    assert np.isfinite(result.quantity("maximum_equivalent_creep_strain"))


@pytest.mark.parametrize("failure_type", [RuntimeError, KeyboardInterrupt])
def test_distributed_creep_late_energy_failure_is_jointly_rejected(monkeypatch, failure_type):
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("requires two or four MPI ranks")
    model, displacement = _model_with_regions(creep=True)
    step = _distributed_step(model, displacement, creep=True)
    step.solve(until=.05)
    saved_u = step.solution.x.array.copy()
    saved_state = step.state.snapshot()
    saved_energy = [item.as_dict() for item in step.energy_history]
    original = step._record_energy

    def fail_after_record(*args, **kwargs):
        original(*args, **kwargs)
        if MPI.COMM_WORLD.rank == 0:
            raise failure_type("injected rank-local energy publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(step, "_record_energy", fail_after_record)
        expected = failure_type if MPI.COMM_WORLD.rank == 0 else RuntimeError
        with pytest.raises(expected, match="energy publication failure"):
            step.solve()
    assert step.accepted_time == .05
    assert len(step.accepted_increments) == 1
    assert not step.attempted_increments[-1].converged
    assert [item.as_dict() for item in step.energy_history] == saved_energy
    np.testing.assert_array_equal(step.solution.x.array, saved_u)
    for name, value in saved_state.items():
        np.testing.assert_array_equal(step.state.snapshot()[name], value)
    step.solve()
    assert step.accepted_time == .1
    reference_model, reference_u = _model_with_regions(creep=True)
    reference = _distributed_step(reference_model, reference_u, creep=True)
    reference.solve(until=.05)
    reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array,
                               rtol=1.e-10, atol=1.e-12)
    for name, value in reference.state.snapshot().items():
        np.testing.assert_allclose(step.state.snapshot()[name], value,
                                   rtol=1.e-10, atol=1.e-12)


def test_creep_elastic_trial_invalid_history_fails_collectively():
    domain = dolfinx_mesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1)
    state = constitutive.CreepQuadratureState.create(domain, degree=2)
    law = constitutive.isotropic_power_law(
        young=1000., poisson=.3, density=1., coefficient=1.e-6,
        stress_exponent=2., reference_stress=1.)
    if MPI.COMM_WORLD.rank == 0:
        state.creep_strain.function.x.array[0] = np.nan
    before_stress = state.stress.values.copy()
    before_trial = state.trial_creep_strain.values.copy()
    with pytest.raises(RuntimeError, match="Rank 0:.*Committed creep strain must be finite"):
        state.update(None, law, time_start=0., time_end=.1,
                     elastic_trial_values=np.zeros_like(state.stress.values))
    np.testing.assert_array_equal(state.stress.values, before_stress)
    np.testing.assert_array_equal(state.trial_creep_strain.values, before_trial)


def test_creep_elastic_trial_matches_total_strain_with_committed_history():
    domain = dolfinx_mesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1)
    total = constitutive.CreepQuadratureState.create(domain, degree=2)
    incremental = constitutive.CreepQuadratureState.create(domain, degree=2)
    law = constitutive.isotropic_power_law(
        young=1000., poisson=.3, density=1., coefficient=1.e-6,
        stress_exponent=2., reference_stress=1.)
    shape = total.stress.values.shape
    old = np.broadcast_to(np.diag([.1, -.05, -.05]), shape).copy()
    elastic = np.broadcast_to(np.diag([.001, -.0005, -.0005]), shape).copy()
    for state in (total, incremental):
        state.creep_strain.assign(old)
        state.equivalent_creep_strain.assign(
            np.full_like(state.equivalent_creep_strain.values, .1))
    total.update(old + elastic, law, time_start=0., time_end=.1)
    incremental.update(None, law, time_start=0., time_end=.1,
                       elastic_trial_values=elastic)
    for name in ("stress", "tangent", "trial_creep_strain", "trial_equivalent_creep_strain"):
        np.testing.assert_allclose(getattr(incremental, name).values,
                                   getattr(total, name).values, rtol=1.e-10, atol=1.e-11)
    np.testing.assert_array_equal(incremental.creep_strain.values, old)


def test_distributed_j2_global_newton_balances_partition_interface():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("distributed J2 equilibrium acceptance requires two or four ranks")
    model, displacement = _model_with_regions(creep=False)
    step = _distributed_step(model, displacement, creep=False)
    result = step.solve_result()

    assert step.last_solve_info.completed_step
    assert step.last_solve_info.increments[-1].residual_norm < 1.0e-8
    assert result.quantity("maximum_equivalent_plastic_strain") == pytest.approx(0.0)


def test_public_model_step_dispatches_distributed_j2_without_private_switch():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("public distributed J2 dispatch acceptance requires two or four ranks")
    model, displacement = _model_with_regions(creep=False)
    step = model.step(
        target=displacement,
        incrementation=steps.fixed(2),
        solver_options=solvers.newton(maximum_iterations=15, line_search="basic"),
        progress=False,
    )

    result = step.solve_result()

    assert step.last_solve_info.completed_step
    assert result.quantity("maximum_equivalent_plastic_strain") == pytest.approx(0.0)


def test_distributed_creep_global_newton_evolves_regional_state():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("distributed creep equilibrium acceptance requires two or four ranks")
    model, displacement = _model_with_regions(creep=True)
    step = _distributed_step(model, displacement, creep=True)
    result = step.solve_result()

    assert step.last_solve_info.completed_step
    assert step.last_solve_info.increments[-1].residual_norm < 1.0e-7
    assert result.quantity("maximum_equivalent_creep_strain") > 0.0


def test_distributed_viscoelastic_global_equilibrium_matches_exact_relaxation(
    tmp_path,
):
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("distributed viscoelastic acceptance requires two or four ranks")
    domain = dolfinx_mesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1)
    model = models.create(
        study=studies.viscoelastic_solid(dimension=3),
        mesh=domain,
        name="distributed_viscoelastic_patch",
    )
    displacement = model.field(fields.displacement(domain))
    material = model.material(
        constitutive.IsotropicGeneralizedMaxwell.from_prony(
            instantaneous_young_modulus=1000.0,
            instantaneous_poisson_ratio=0.0,
            shear_relaxation_ratios=[0.4],
            bulk_relaxation_ratios=[0.4],
            relaxation_times=[1.0],
        )
    )
    model.fix(displacement, on=mesh.face(domain, axis="x", value=0.0), component=0)
    model.fix(displacement, on=mesh.face(domain, axis="y", value=0.0), component=1)
    model.fix(displacement, on=mesh.face(domain, axis="z", value=0.0), component=2)
    model.fix(
        displacement,
        on=mesh.face(domain, axis="x", value=1.0),
        component=0,
        value=0.01,
    )
    root = str(tmp_path) if MPI.COMM_WORLD.rank == 0 else None
    root = MPI.COMM_WORLD.bcast(root, root=0)
    step = model.step(
        target=displacement,
        material=material,
        duration=2.0,
        steps=2,
        amplitude=amplitudes.tabular([0.0, 1.0, 2.0], [0.0, 1.0, 1.0]),
        checkpoint=checkpointing.every(
            1,
            directory=Path(root) / "viscoelastic",
            keep_last=1,
        ),
        progress=False,
    )
    simulation = step.solve_result()
    stress = results.average(
        step.state.stress.function[0, 0], measure=step.state.measure
    )
    expected = 0.01 * (
        600.0 + 400.0 * (1.0 - np.exp(-1.0)) * np.exp(-1.0)
    )

    assert step.last_solve_info.completed_step
    assert stress == pytest.approx(expected, rel=1.0e-9)
    assert simulation.histories["constitutive_energy_residual"].latest == pytest.approx(
        0.0,
        abs=1.0e-11,
    )
    assert all(
        item == pytest.approx(stress)
        for item in MPI.COMM_WORLD.allgather(stress)
    )
    assert len(step.checkpoints) == 1
    assert step.checkpoints[0].portable is True
    assert step.checkpoints[0].coordinate_value == pytest.approx(2.0)
    assert simulation.metadata["step"]["checkpoint_policy"][
        "effective_portable"
    ] is True
    if MPI.COMM_WORLD.rank == 0:
        assert len(tuple((Path(root) / "viscoelastic").glob("*.checkpoint.json"))) == 1


def test_distributed_viscoelastic_adaptive_time_path_is_collective():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("distributed viscoelastic acceptance requires two or four ranks")
    domain = dolfinx_mesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1)
    model = models.create(
        study=studies.viscoelastic_solid(dimension=3),
        mesh=domain,
        name="distributed_adaptive_viscoelastic_patch",
    )
    displacement = model.field(fields.displacement(domain))
    material = model.material(
        constitutive.IsotropicGeneralizedMaxwell.from_prony(
            instantaneous_young_modulus=1000.0,
            instantaneous_poisson_ratio=0.0,
            shear_relaxation_ratios=[0.4],
            bulk_relaxation_ratios=[0.4],
            relaxation_times=[1.0],
        )
    )
    model.fix(displacement, on=mesh.face(domain, axis="x", value=0.0), component=0)
    model.fix(displacement, on=mesh.face(domain, axis="y", value=0.0), component=1)
    model.fix(displacement, on=mesh.face(domain, axis="z", value=0.0), component=2)
    model.fix(
        displacement,
        on=mesh.face(domain, axis="x", value=1.0),
        component=0,
        value=0.01,
    )
    step = model.step(
        target=displacement,
        material=material,
        duration=2.0,
        incrementation=steps.automatic(
            initial=1.0,
            minimum=1.0 / 128.0,
            maximum=1.0,
            max_increments=128,
            max_cutbacks=10,
            cutback_factor=0.5,
        ),
        time_error_tolerance=3.0e-3,
        amplitude=amplitudes.Amplitude(
            name="quadratic_loading",
            value=lambda time: (time / 2.0) ** 2,
            serializable=False,
        ),
        progress=False,
    )
    step.solve()

    path = tuple(item.end_time for item in step.accepted_increments)
    attempts = len(step.attempted_increments)
    assert step.last_solve_info.completed_step
    assert attempts > len(path)
    assert all(candidate == path for candidate in MPI.COMM_WORLD.allgather(path))
    assert all(
        candidate == attempts
        for candidate in MPI.COMM_WORLD.allgather(attempts)
    )


def test_distributed_j2_cutback_rollback_matches_fixed_reference():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("distributed J2 rollback acceptance requires two or four ranks")
    cutback_model, cutback_u = _model_with_regions(creep=False, yielding=True)
    cutback = _distributed_step(cutback_model, cutback_u, creep=False)
    cutback.incrementation = steps.automatic(
        initial=1.0,
        minimum=1.0e-3,
        maximum=1.0,
        max_increments=40,
        max_cutbacks=10,
        cutback_factor=0.5,
        maximum_inelastic_increment=7.0e-4,
    )
    cutback.solve()

    assert cutback.last_solve_info.completed_step
    assert any(not item.converged for item in cutback.attempted_increments)
    accepted_path = tuple(
        item.load_factor for item in cutback.accepted_increments
    )
    reference_model, reference_u = _model_with_regions(
        creep=False, yielding=True
    )
    reference = _distributed_step(reference_model, reference_u, creep=False)
    reference.incrementation = steps.at(*accepted_path)
    reference.solve()

    reference_keys, reference_values = _owned_state_by_cell(reference)
    cutback_keys, cutback_values = _owned_state_by_cell(cutback)
    np.testing.assert_array_equal(cutback_keys, reference_keys)
    np.testing.assert_allclose(cutback_values, reference_values, rtol=1.0e-10, atol=1.0e-12)


def test_portable_quadrature_state_rejects_changed_material_contract(tmp_path):
    if MPI.COMM_WORLD.size != 1:
        pytest.skip("portable material identity rejection is a serial unit test")
    model, displacement = _model_with_regions(creep=False)
    original = constitutive.QuadratureMaterialMap.from_assignments(
        displacement.value.function_space.mesh,
        model.materials,
        material_type=constitutive.J2LinearIsotropicHardening,
    )
    state = constitutive.J2QuadratureState.create(original.domain, degree=2)
    state.equivalent_plastic_strain.assign(
        np.linspace(0.0, 0.1, len(state.equivalent_plastic_strain.values))
    )
    archive = state.save(tmp_path / "j2", material=original)

    altered_materials = dict(original.materials)
    first_region = min(altered_materials)
    selected = altered_materials[first_region]
    altered_materials[first_region] = constitutive.J2LinearIsotropicHardening(
        young=selected.young,
        poisson=selected.poisson,
        yield_stress=selected.yield_stress * 1.01,
        hardening_modulus=selected.hardening_modulus,
    )
    altered = constitutive.QuadratureMaterialMap(
        original.domain,
        altered_materials,
        original.cell_regions,
        original.region_names,
    )
    restored = constitutive.J2QuadratureState.create(original.domain, degree=2)
    with pytest.raises(ValueError, match="mesh, rule, material regions"):
        restored.load(archive, material=altered)


def test_distributed_quadrature_updates_dispatch_regional_j2_and_creep():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("distributed quadrature acceptance requires two or four ranks")
    j2_model, j2_displacement = _model_with_regions(creep=False)
    j2_map = constitutive.QuadratureMaterialMap.from_assignments(
        j2_displacement.value.function_space.mesh,
        j2_model.materials,
        material_type=constitutive.J2LinearIsotropicHardening,
    )
    j2 = constitutive.J2QuadratureState.create(j2_map.domain, degree=2)
    j2_strain = np.zeros((len(j2.stress.values), 3, 3))
    j2_strain[:, 0, 0] = 1.0e-3
    j2_update = j2.update(j2_strain, j2_map)

    creep_model, creep_displacement = _model_with_regions(creep=True)
    creep_map = constitutive.QuadratureMaterialMap.from_assignments(
        creep_displacement.value.function_space.mesh,
        creep_model.materials,
        material_type=constitutive.IsotropicPowerLawCreepMaterial,
    )
    creep = constitutive.CreepQuadratureState.create(creep_map.domain, degree=2)
    creep_strain = np.zeros((len(creep.stress.values), 3, 3))
    creep_strain[:, 0, 0] = 2.0e-3
    creep_strain[:, 1, 1] = -1.0e-3
    creep_strain[:, 2, 2] = -1.0e-3
    creep_update = creep.update(
        creep_strain,
        creep_map,
        time_start=0.0,
        time_end=0.1,
    )

    j2_cells = j2_map.domain.topology.index_map(j2_map.domain.topology.dim)
    creep_cells = creep_map.domain.topology.index_map(creep_map.domain.topology.dim)
    assert j2_update["points"] == j2_cells.size_global * len(j2.stress.points)
    assert creep_update["points"] == creep_cells.size_global * len(creep.stress.points)
    assert set(j2_map.cell_regions[: j2_cells.size_local]) <= {1, 2}
    assert set(creep_map.cell_regions[: creep_cells.size_local]) <= {1, 2}


def test_distributed_incomplete_material_coverage_fails_collectively():
    if MPI.COMM_WORLD.size not in (2, 4):
        pytest.skip("collective material-map failure requires two or four ranks")
    model, displacement = _model_with_regions(creep=False)
    with pytest.raises(ValueError, match="do not cover every owned cell"):
        constitutive.QuadratureMaterialMap.from_assignments(
            displacement.value.function_space.mesh,
            model.materials[:1],
            material_type=constitutive.J2LinearIsotropicHardening,
        )


def test_elastic_matrix_with_yielding_inclusion():
    """The high-yield matrix remains elastic under this load; only the core flows."""
    domain = mesh.cuboid((0., 0., 0.), (3., 3., 3.), (3, 3, 3),
                         cell_type="hexahedron", comm=MPI.COMM_WORLD)
    model = models.create(study=studies.nonlinear_static(physics="solid_mechanics", dimension=3), mesh=domain)
    u = model.field(fields.displacement(domain))

    def core(x):
        return np.all((x > 1.) & (x < 2.), axis=0)

    regions = mesh.partition_cells(domain, matrix=lambda x: ~core(x), inclusion=core)
    for region, strength in ((regions.matrix, 1.e6), (regions.inclusion, .4)):
        model.material(constitutive.J2LinearIsotropicHardening(
            young=1000., poisson=.3, yield_stress=strength, hardening_modulus=100.), region=region)
    for i, axis in enumerate("xyz"):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0.), component=i)
    model.fix(u, on=mesh.face(domain, axis="x", value=3.), component=0, value=.006)
    step = model.step(target=u, incrementation=steps.fixed(3), progress=False)
    step.solve()
    _, plastic = _owned_state_by_cell(step)
    core_ids = step.material.cell_regions[:len(plastic)] == 2
    count = domain.comm.allreduce(int(core_ids.sum()), op=MPI.SUM)
    assert count == 1
    np.testing.assert_array_equal(plastic[~core_ids], 0.)
    assert np.all(plastic[core_ids] > 0.)
