# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Second order in time, without a structural mechanics Study."""
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, mesh, operators, problems, time


def oscillator():
    domain = mesh.rectangle((0., 0.), (1., 1.), (3, 3), cell_type="triangle", comm=MPI.COMM_SELF)
    w = fields.scalar_unknown(domain, name="amplitude", value=1.)
    mass = operators.mass_operator(w)
    return w, operators.second_order_system(mass, operators.scale(mass, 4.))


def run(n=20, **kwargs):
    w, system = oscillator()
    return problems.second_order_transient_run(
        system, current=w, initial_velocity=lambda x: 0.*x[0]+.6,
        dt=1./n, steps=n, progress=False, **kwargs)


def test_free_vibration_phase_energy_and_consistent_initial_acceleration():
    errors = []
    for n in (10, 20, 40):
        step = run(n)
        np.testing.assert_allclose(step.state.a.value.x.array, -4., rtol=0, atol=1.e-12)
        step.solve_result()
        u = step.state.u.value.x.array
        errors.append(np.max(np.abs(u - (np.cos(2.) + .3*np.sin(2.)))))
        np.testing.assert_allclose(step.state.a.value.x.array, -4.*u, rtol=0, atol=1.e-12)
        energy = [frame["total_mechanical_energy"] for frame in step.history_records]
        assert len(energy) == n+1
        np.testing.assert_allclose(energy, 2.18, rtol=0, atol=1.e-12)
    assert np.all(-np.diff(np.log2(errors)) > 1.98)


def test_resume_includes_velocity_and_acceleration(tmp_path):
    step = run()
    step.run(until_step=7)
    path = step.save_checkpoint(tmp_path / "state")
    restart = run()
    restart.load_checkpoint(path)
    restart.run()
    continuous = run()
    continuous.run()
    for name in ("u", "v", "a"):
        np.testing.assert_allclose(getattr(restart.state, name).value.x.array,
                                   getattr(continuous.state, name).value.x.array, rtol=0, atol=1e-12)


def test_vector_system_uses_load_at_zero_and_every_endpoint():
    w, _ = oscillator()
    domain = w.space.mesh
    y = fields.vector_unknown(domain, name="mode")
    mass = operators.mass_operator(y)
    load = fem.Constant(domain, np.zeros(2))
    applied = operators.from_ufl(ufl.inner(load, y.test)*ufl.dx, name="forcing")
    system = operators.second_order_system(mass, operators.scale(mass, 2.),
                                           C=operators.scale(mass, .5), F=applied)
    # u = (t², -2t²) is reproduced exactly by average acceleration.
    scale = np.array([1., -2.])
    times = []

    def force(t):
        times.append(t)
        load.value = (2. + t + 2.*t*t)*scale

    step = problems.second_order_transient_run(
        system, current=y, dt=.25, steps=4, update_load=force, progress=False)
    step.solve_result()
    assert times == [0., .25, .5, .75, 1.]
    for component, factor in zip((step.state.u, step.state.v, step.state.a), (1., 2., 2.)):
        np.testing.assert_allclose(component.value.x.array.reshape(-1, 2) - factor*scale,
                                   0., atol=1e-12, rtol=0)


def test_fixed_supports_require_compatible_initial_data():
    w, system = oscillator()
    dofs = fem.locate_dofs_geometrical(w.space, lambda x: np.isclose(x[0], 0.))
    fixed = fem.dirichletbc(1., dofs, w.space)
    options = dict(current=w, bcs=[fixed], dt=.02, steps=3, progress=False)
    with pytest.raises(ValueError, match="zero support velocity"):
        problems.second_order_transient_run(system, initial_velocity=lambda x: x[1], **options)
    step = problems.second_order_transient_run(system, **options)
    step.run()
    np.testing.assert_array_equal(w.value.x.array[dofs], 1.)
    np.testing.assert_array_equal(step.state.v.value.x.array[dofs], 0.)


def test_load_callback_cannot_change_stiffness_or_advance_on_failure():
    w, system = oscillator()
    k = fem.Constant(w.space.mesh, 4.)
    stiffness = operators.from_ufl(k*w.trial*w.test*ufl.dx, name="spring")
    system = operators.second_order_system(system.M, stiffness)
    calls = []

    def change(t):
        calls.append(t)
        k.value = 4. + t

    step = problems.second_order_transient_run(
        system, current=w, dt=.1, steps=2, update_load=change, progress=False)
    with pytest.raises(ValueError, match="must remain fixed"):
        step.run()
    assert calls == [0., .1] and not step.completed_steps
    np.testing.assert_array_equal(w.value.x.array, 1.)
    assert float(k.value) == 4.


@pytest.mark.parametrize("fault", ["callback", "nonfinite", "solve"])
def test_failed_trial_restores_load_and_allows_retry(fault, monkeypatch):
    w, system = oscillator()
    load = fem.Constant(w.space.mesh, 0.)
    source = fem.Function(w.space)
    force = operators.from_ufl((load + source)*w.test*ufl.dx, name="load")
    forced = operators.second_order_system(system.M, system.K, F=force)
    calls = []

    def update(t):
        calls.append(t)
        load.value = 6. + 4.*t*t
        source.x.array[:] = 0.
        if t == .5 and fault == "callback":
            source.x.array[:] = 11.
            raise ValueError("bad load")
        if t == .5 and fault == "nonfinite":
            source.x.array[0] = np.nan

    step = problems.second_order_transient_run(
        forced, current=w, dt=.25, steps=4, update_load=update, progress=False)
    step.run(until_step=1)
    with monkeypatch.context() as patch:
        if fault == "solve":
            def fail():
                step.state.a_next.value.x.array[:] = -99.
                raise ValueError("failed trial")
            patch.setattr(step, "_solve_problem", fail)
        with pytest.raises(ValueError, match="bad load|finite|failed trial"):
            step.run()
    assert step.completed_steps == 1 and float(load.value) == 6.25
    assert calls == [0., .25, .5]  # No speculative replay of user code.
    np.testing.assert_array_equal(source.x.array, 0.)
    np.testing.assert_array_equal(step.state.a_next.value.x.array, step.state.a.value.x.array)
    fault = None
    step.run()
    # u = 1 + t², v = 2t, a = 2.
    for field in (step.state.u, step.state.v, step.state.a):
        np.testing.assert_allclose(field.value.x.array, 2., atol=1e-12, rtol=0)


def test_composed_rhs_preserves_individual_checkpoint_identities(tmp_path):
    def make(gain, *, effects="rhs"):
        w, system = oscillator()
        rhs = fem.Constant(w.space.mesh, 0.)
        force = operators.from_ufl(rhs*w.test*ufl.dx, name="force")
        inputs = time.compose_inputs(
            time.input_update(lambda t: setattr(rhs, "value", t), effects="rhs",
                              name="ramp", identity={"slope": 1.}),
            time.input_update(lambda t: setattr(rhs, "value", float(rhs.value)*gain),
                              effects=effects, name="scale", identity={"gain": gain}))
        return problems.second_order_transient_run(
            operators.second_order_system(system.M, system.K, F=force),
            current=w, update_load=inputs, dt=.1, steps=3, progress=False)

    step = make(2.)
    step.run(until_step=1)
    path = step.save_checkpoint(tmp_path / "checkpoint")
    make(2.).load_checkpoint(path)
    with pytest.raises(ValueError, match="time inputs"):
        make(3.).load_checkpoint(path)
    with pytest.raises(ValueError, match="right-hand-side"):
        make(2., effects="operator")


@pytest.mark.parametrize("dt, steps", [(np.nan, 3), (.1, 1.5), (0., 5), (.2, 0)])
def test_invalid_grid_rejected_before_loading(dt, steps):
    with pytest.raises(ValueError, match="finite dt"):
        problems.second_order_transient_run(None, current=None, dt=dt, steps=steps)


def test_preflight_includes_weighted_operators_and_diagnostics():
    from agentfem.backends import precompiled

    w, system = oscillator()
    damping = operators.scale(system.M, .5)
    force = operators.from_ufl(w.test*ufl.dx, name="drive")
    system = operators.second_order_system(system.M, system.K, C=damping, F=force)
    forms = list(precompiled.problem_integrals(system, norms=(w.value,)))
    # The serial corrector uses unscaled integrals; energy uses the actual K.
    assert {f.signature() for f in forms} == {
        f.signature() for f in (system.M.expression, system.K.expression,
                                force.expression, ufl.inner(w.value, w.value)*ufl.dx)}


def test_missing_mass_fails_before_any_steps(monkeypatch):
    import dolfinx
    from agentfem.backends import _compiled_forms as pack

    w, system = oscillator()
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    monkeypatch.setattr(pack, "_manifest", lambda root: ({}, {}))
    monkeypatch.setattr(fem, "form", lambda *a, **kw: pytest.fail("unexpected JIT"))
    with pytest.raises(pack.UnsupportedForm, match="key="):
        problems.second_order_transient_run(system, current=w, dt=.1, steps=2)
    np.testing.assert_array_equal(w.value.x.array, 1.)
