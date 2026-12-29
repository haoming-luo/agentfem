# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Newton trials stay on the new Dirichlet space, with accepted rollback."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, fields, mesh, models, steps, studies


def make_step(family, material_points=(), *, cells=(1, 1, 1), accuracy=None):
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), cells,
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    model = models.create(study=studies.creep_solid(), mesh=domain)
    u = model.field(fields.displacement(domain))
    elastic = dict(young=200_000., poisson=.3, density=1.)
    creep = (constitutive.isotropic_sinh(**elastic, coefficient=1.e-5, stress_scale=100., exponent=2.)
             if family == "sinh" else constitutive.isotropic_power_law(
                 **elastic, coefficient=1.e-5, reference_stress=100., stress_exponent=3.))
    if family == "joint":
        creep = constitutive.CreepPlasticityMaterial(
            creep=creep, plastic=constitutive.J2LinearIsotropicHardening(
                young=200_000., poisson=.3, yield_stress=100., hardening_modulus=1000.))
    model.material(creep)
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i + 1), component=i, value=0.)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=.002)
    return model.step(target=u, duration=2., progress=False, incrementation=steps.fixed(8),
                      material_points=material_points,
                      creep_strain_error_tolerance=accuracy,
                      amplitude=amplitudes.tabular([0., .5, 1., 1.5, 2.], [0., 1., 1., -1., -1.]))


def test_small_strain_plasticity_trials_obey_prescribed_boundary(monkeypatch):
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, nonlinear=True), mesh=domain)
    u = model.field(fields.displacement(domain))
    model.material(constitutive.J2LinearIsotropicHardening(
        young=200_000., poisson=.3, yield_stress=100., hardening_modulus=1000.))
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i + 1), component=i, value=0.)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=.002)
    step = model.step(target=u, progress=False, incrementation=steps.fixed(8),
                      amplitude=amplitudes.tabular([0., .25, .5, .75, 1.], [0., 1., 1., -1., -1.]))
    original = step.state.update
    calls = []

    def observe(*args, **kwargs):
        actual = step.solution.x.array.copy()
        expected = actual.copy()
        for bc in step.bcs:
            bc.set(expected)
        np.testing.assert_allclose(actual, expected, atol=1.e-15, rtol=0.)
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(step.state, "update", observe)
    step.solve()
    assert calls


@pytest.mark.parametrize("family", ["power", "sinh", "joint"])
def test_every_material_trial_obeys_target_boundary_and_failed_step_rolls_back(monkeypatch, family):
    step = make_step(family)
    original = step.state.update
    calls = []

    def observe(*args, **kwargs):
        actual = step.solution.x.array.copy()
        expected = actual.copy()
        for bc in step.bcs:
            bc.set(expected)
        np.testing.assert_allclose(actual, expected, atol=1.e-15, rtol=0.)
        calls.append(kwargs["time_end"])
        return original(*args, **kwargs)

    monkeypatch.setattr(step.state, "update", observe)
    step.solve(until=1.)
    assert calls
    saved_u = step.solution.x.array.copy()
    saved_state = step.state.snapshot()
    saved_stress = step.state.stress.values.copy()

    def fail(*args, **kwargs):
        observe(*args, **kwargs)
        raise RuntimeError("injected trial failure after imposing new boundary")

    monkeypatch.setattr(step.state, "update", fail)
    with pytest.raises(RuntimeError, match="fixed creep increment"):
        step.solve()
    assert step.accepted_time == 1.
    np.testing.assert_array_equal(step.solution.x.array, saved_u)
    # solve() refreshes stress from accepted strain/state before its attempt;
    # equivalent elastic expressions can differ in their last rounding bits.
    np.testing.assert_allclose(step.state.stress.values, saved_stress, rtol=1.e-13, atol=1.e-12)
    for name, values in saved_state.items():
        np.testing.assert_array_equal(step.state.snapshot()[name], values)
    expected = saved_u.copy()
    for bc in step.bcs:
        bc.set(expected)
    np.testing.assert_allclose(expected, saved_u, atol=1.e-15, rtol=0.)

    monkeypatch.setattr(step.state, "update", observe)
    step.solve()
    full = make_step(family)
    full.solve()
    np.testing.assert_allclose(step.solution.x.array, full.solution.x.array, atol=1.e-12)
    np.testing.assert_allclose(step.state.stress.values, full.state.stress.values, atol=1.e-7)
    for name, values in full.state.snapshot().items():
        np.testing.assert_allclose(step.state.snapshot()[name], values, atol=1.e-12)


@pytest.mark.parametrize('family', ['power', 'sinh', 'joint'])
def test_energy_record_failure_keeps_last_accepted_state(monkeypatch, tmp_path, family):
    from agentfem import results
    points = (results.material_point('gauge', cell=0, point=0),)
    step = make_step(family, material_points=points)
    step.solve(until=1.)
    old_u = step.solution.x.array.copy()
    old_state = step.state.snapshot()
    old_stress = step.state.stress.values.copy()
    old_tangent = step.state.tangent.values.copy()
    old_energy = list(step.energy_history)
    old_points = list(step._point_history.frames)
    old_accepted = list(step.accepted_increments)
    original = step._record_energy

    def fail_after_record(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError('injected accepted energy publication failure')

    monkeypatch.setattr(step, '_record_energy', fail_after_record)
    with pytest.raises(RuntimeError, match='energy publication failure'):
        step.solve()
    assert step.accepted_time == 1.
    np.testing.assert_array_equal(step.solution.x.array, old_u)
    np.testing.assert_array_equal(step.state.stress.values, old_stress)
    np.testing.assert_array_equal(step.state.tangent.values, old_tangent)
    for name, value in old_state.items():
        np.testing.assert_array_equal(step.state.snapshot()[name], value)
    assert step.energy_history == old_energy
    assert len(step._point_history.frames) == len(old_points)
    assert step.accepted_increments == old_accepted
    checkpoint = step.save_checkpoint(tmp_path / 'after-recording-failure.npz')
    resumed = make_step(family, material_points=points)
    resumed.load_checkpoint(checkpoint)
    resumed.solve()

    monkeypatch.setattr(step, '_record_energy', original)
    step.solve()
    full = make_step(family, material_points=points)
    full.solve()
    np.testing.assert_allclose(step.solution.x.array, full.solution.x.array, atol=1.e-12)
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1.e-12)
    assert len(step.energy_history) == len(full.energy_history)
    np.testing.assert_allclose(
        [frame.creep_dissipation for frame in step.energy_history],
        [frame.creep_dissipation for frame in full.energy_history], rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(
        [frame.creep_dissipation for frame in resumed.energy_history],
        [frame.creep_dissipation for frame in full.energy_history], rtol=1.e-10, atol=1.e-12)


def test_record_failure_retains_earlier_increments_from_same_call(monkeypatch):
    step = make_step('power')
    original = step._record_energy

    def fail_at_sixth(time, *args, **kwargs):
        original(time, *args, **kwargs)
        if time == 1.5:
            raise RuntimeError('sixth increment record failed')

    monkeypatch.setattr(step, '_record_energy', fail_at_sixth)
    with pytest.raises(RuntimeError, match='sixth increment'):
        step.solve()
    assert step.accepted_time == 1.25
    assert len(step.accepted_increments) == len(step.energy_history) == 5
    assert not step.attempted_increments[-1].converged
    assert len(step.last_solve_info.increments) == 5
    assert not step.last_solve_info.converged
    assert 'recording failed' in step.attempted_increments[-1].rejection_reason
    monkeypatch.setattr(step, '_record_energy', original)
    step.solve()
    full = make_step('power')
    full.solve()
    assert len(step.accepted_increments) == len(step.energy_history) == 8
    np.testing.assert_allclose(step.solution.x.array, full.solution.x.array, atol=1.e-12)


def test_progress_callback_failure_does_not_lose_accepted_increment(tmp_path):
    class FailingReporter:
        def emit(self, event):
            if event.kind == 'increment_converged':
                raise RuntimeError('reporter unavailable')

    step = make_step('power')
    step.progress = FailingReporter()
    with pytest.raises(RuntimeError, match='reporter unavailable'):
        step.solve()
    assert step.accepted_time == .25
    assert len(step.accepted_increments) == len(step.energy_history) == 1
    assert len(step.last_solve_info.increments) == 1
    assert not step.last_solve_info.completed_step
    checkpoint = step.save_checkpoint(tmp_path / 'after-reporter-failure.npz')
    resumed = make_step('power')
    resumed.load_checkpoint(checkpoint)
    resumed.solve()
    full = make_step('power')
    full.solve()
    assert len(resumed.accepted_increments) == 8
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1.e-12)


@pytest.mark.parametrize('portable', [False, True])
@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt])
def test_checkpoint_interruption_preserves_live_state(monkeypatch, tmp_path, portable, failure):
    source = make_step('joint')
    source.solve(until=1.5)
    checkpoint = source.save_checkpoint(tmp_path / 'later.npz', portable=portable)
    receiving = make_step('joint')
    receiving.solve(until=.5)
    before_u = receiving.solution.x.array.copy()
    before_state = receiving.state.snapshot()
    before_energy = list(receiving.energy_history)
    before_work = {key: value.copy() for key, value in receiving.state.plastic_energy_increments.items()}
    original = receiving._load_checkpoint_payload

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise failure('checkpoint restoration interrupted')

    monkeypatch.setattr(receiving, '_load_checkpoint_payload', interrupt)
    with pytest.raises(failure, match='checkpoint restoration interrupted'):
        receiving.load_checkpoint(checkpoint)
    assert receiving.accepted_time == .5
    assert receiving.energy_history == before_energy
    np.testing.assert_array_equal(receiving.solution.x.array, before_u)
    for key, value in before_state.items():
        np.testing.assert_array_equal(receiving.state.snapshot()[key], value)
    for key, value in before_work.items():
        np.testing.assert_array_equal(receiving.state.plastic_energy_increments[key], value)
    monkeypatch.setattr(receiving, '_load_checkpoint_payload', original)
    receiving.solve()
    full = make_step('joint')
    full.solve()
    np.testing.assert_allclose(receiving.solution.x.array, full.solution.x.array, atol=1.e-12)


def test_point_record_failure_restores_plastic_energy_increments(monkeypatch):
    from agentfem import results
    step = make_step('joint', material_points=(results.material_point('gauge', cell=0, point=0),))
    step.solve(until=1.)
    before = {key: value.copy() for key, value in step.state.plastic_energy_increments.items()}
    old_records = list(step.energy_history)
    original = step._prepare_point_frame

    def fail(*args, **kwargs):
        raise RuntimeError('point recording unavailable')

    monkeypatch.setattr(step, '_prepare_point_frame', fail)
    with pytest.raises(RuntimeError, match='point recording unavailable'):
        step.solve()
    assert step.accepted_time == 1.
    assert step.energy_history == old_records
    for key, value in before.items():
        np.testing.assert_array_equal(step.state.plastic_energy_increments[key], value)
    monkeypatch.setattr(step, '_prepare_point_frame', original)
    step.solve()
    full = make_step('joint')
    full.solve()
    np.testing.assert_allclose(step.solution.x.array, full.solution.x.array, atol=1.e-12)


@pytest.mark.parametrize('phase', ['trial', 'energy', 'accuracy', 'points'])
def test_interruption_preserves_last_accepted_state(monkeypatch, phase):
    from agentfem import results
    step = make_step('joint', material_points=(results.material_point('gauge', cell=0, point=0),),
                     accuracy=1.)
    step.solve(until=1.)
    before_u = step.solution.x.array.copy()
    before_state = step.state.snapshot()
    before_energy = list(step.energy_history)
    before_points = len(step._point_history.frames)
    name = {'trial': '_solve_increment', 'energy': '_record_energy',
            'accuracy': '_creep_strain_error_estimate', 'points': '_prepare_point_frame'}[phase]
    original = getattr(step, name)

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt('user interruption')

    monkeypatch.setattr(step, name, interrupt)
    with pytest.raises(KeyboardInterrupt):
        step.solve()
    assert step.accepted_time == 1.
    assert step.energy_history == before_energy
    assert len(step._point_history.frames) == before_points
    np.testing.assert_array_equal(step.solution.x.array, before_u)
    for key, value in before_state.items():
        np.testing.assert_array_equal(step.state.snapshot()[key], value)
    monkeypatch.setattr(step, name, original)
    step.solve()
    full = make_step('joint')
    full.solve()
    np.testing.assert_allclose(step.solution.x.array, full.solution.x.array, atol=1.e-12)
