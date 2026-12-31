# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check initial dynamics against a single exact semidiscrete axial mode."""
import numpy as np
import pytest
import ufl

from agentfem import amplitudes, fields, mesh, models, operators, results, state, studies


def _strip(*, start=None, method="newmark", extension=0., support=0.,
           offset=0., supplied=None, update=None, generic=False):
    domain = mesh.rectangle((0., 0.), (1., 1.), (1, 4))
    study = studies.dynamic_solid(dimension=2, method=method, assumption="plane_stress")
    rod = models.create(study=study, mesh=domain)
    u = rod.field(fields.vector_unknown(domain, dim=2))
    rod.fix(u, location=mesh.everywhere(), component=1)
    rod.fix(u, on=mesh.face(domain, axis=0, value=0.), component=0, value=support)
    u.value.interpolate(lambda x: np.vstack((offset + extension*x[0], x[1]*0.)))
    m = operators.from_ufl(10.*ufl.dot(u.trial, u.test)*ufl.dx, name="inertia")
    k = operators.from_ufl(1000.*u.trial[0].dx(0)*u.test[0].dx(0)*ufl.dx, name="axial")
    if start is not None:
        rod.traction((1., 0.), on=mesh.face(domain, axis="x", value=1.),
                     amplitude=amplitudes.tabular([0., .001, .002], [start, 1., 1.]))
    if generic:
        from agentfem import problems

        return problems.second_order_transient_run(
            operators.second_order_system(m, k), current=u, constraints=rod.constraints,
            dt=.001, steps=2, progress=False)
    initial = None
    if supplied is not None:
        initial = state.second_order_state(u)
        initial.a.value.interpolate(lambda x: np.vstack((supplied*x[0], x[1]*0.)))
    return rod.step(target=u, K=k, M=m, state=initial, method=method,
                    dt=.001, steps=2, update_load=update, progress=False)


def _tip(step):
    try:
        history = results.dynamic_history("tip", at=(1., .5), dimension=2)
        return step.solve_result(history=history).histories
    finally:
        step.close()


@pytest.mark.parametrize("start,extension,a0", [(1., 0., .3), (0., 0., 0.), (None, .001, -.3)])
def test_initial_load_and_free_release_in_one_mode(start, extension, a0):
    # Uniform cross section, one element along x: m = 10/3, k = 1000.
    histories = _tip(_strip(start=start, extension=extension))
    dt, m, k = .001, 10. / 3., 1000.
    predictor = extension + dt**2 * a0 / 4.
    a1 = ((1. if start is not None else 0.) - k*predictor) / (m + k*dt**2/4.)
    np.testing.assert_allclose(histories["tip.A1"].values[:2], [a0, a1], atol=1.e-12, rtol=0)
    np.testing.assert_allclose(histories["tip.V1"].values[1], dt*(a0+a1)/2., atol=1.e-14, rtol=0)


def test_supplied_state_is_not_reset_by_model():
    histories = _tip(_strip(start=1., supplied=.123))
    assert histories["tip.A1"].values[0] == pytest.approx(.123)


def test_supplied_acceleration_must_respect_fixed_supports():
    step = _strip(supplied=.123)
    step.state.a.value.x.array[:] = .123
    with pytest.raises((ValueError, RuntimeError), match="matching fixed supports"):
        _tip(step)


def test_nonzero_fixed_support_requires_compatible_initial_field():
    with pytest.raises((ValueError, RuntimeError), match="matching fixed supports"):
        _tip(_strip(support=.0001))
    histories = _tip(_strip(support=.0001, offset=.0001))
    np.testing.assert_allclose(histories["tip.U1"].values, .0001, rtol=0, atol=1.e-14)


@pytest.mark.parametrize("method", ["newmark", "generalized_alpha", "generic"])
def test_restart_requires_compatible_motion_even_without_load_callback(tmp_path, method):
    def create(x):
        return _strip(method="newmark" if method == "generic" else method,
                      generic=method == "generic", offset=x, support=x)

    reference = create(0.)
    comm = reference.state.u.value.function_space.mesh.comm
    path = comm.bcast(str(tmp_path / "support"), root=0)
    reference.run(until_step=1)
    saved = reference.save_checkpoint(path)
    reference.close()
    changed = create(.0001)
    vectors = [x.value.x.array for x in (changed.state.u, changed.state.v, changed.state.a)]
    initial = [x.copy() for x in vectors]
    with pytest.raises((ValueError, RuntimeError), match="matching fixed supports"):
        changed.load_checkpoint(saved)
    assert changed.completed_steps == 0 and not changed.checkpoints
    for value, old in zip(vectors, initial, strict=True):
        np.testing.assert_array_equal(value, old)
    changed.run()
    np.testing.assert_allclose(vectors[0].reshape(-1, 2)[:, 0], .0001, rtol=0, atol=1.e-14)
    same = create(0.)
    same.load_checkpoint(saved)
    same.run()
    np.testing.assert_array_equal(same.state.u.value.x.array, 0.)


@pytest.mark.parametrize("constant", [True, False])
def test_fixed_block_motion_has_same_derivatives_for_constants_and_functions(constant):
    from dolfinx import fem
    from agentfem import problems

    d = mesh.rectangle((0., 0.), (1., 1.), (4, 2))
    u = fields.vector_unknown(d, dim=2)
    space = u.value.function_space
    dofs = fem.locate_dofs_geometrical(space, lambda x: np.isclose(x[0], 0.))
    offset = np.array([.0001, -.0002])
    u.value.x.array.reshape(-1, 2)[:] = offset
    bc = (fem.dirichletbc(offset, dofs, space) if constant
          else fem.dirichletbc(u.value.copy(), dofs))
    k = operators.from_ufl(ufl.inner(ufl.grad(u.trial), ufl.grad(u.test))*ufl.dx, name="K")
    m = operators.from_ufl(ufl.dot(u.trial, u.test)*ufl.dx, name="M")
    step = problems.second_order_transient_run(
        operators.second_order_system(m, k), current=u, bcs=[bc], dt=.001, steps=2,
        progress=False)
    step.run()
    np.testing.assert_allclose(step.state.u.value.x.array.reshape(-1, 2) - offset,
                               0., rtol=0, atol=1.e-14)
    np.testing.assert_allclose(step.state.a.value.x.array, 0., atol=1.e-12)


def test_initial_load_evaluated_once_before_first_segment_not_on_resume():
    times = []
    step = _strip(method="generalized_alpha", start=1., update=times.append)
    assert not times
    step.run(until_step=1)
    assert times[0] == 0.
    step.run()
    assert times == pytest.approx([0., .001*(1.-step.parameters.alpha_f),
                                   .001*(2.-step.parameters.alpha_f)])


@pytest.mark.parametrize("failure_time", [0., .002])
def test_one_rank_rejects_initial_or_later_load_and_all_can_retry(failure_time):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    fail = True

    def update(t):
        if fail and t == failure_time and comm.rank == comm.size - 1:
            raise ValueError("one bad time input")

    reference = _tip(_strip(start=0.))
    step = _strip(start=0., update=update)
    history = results.dynamic_history("tip", at=(1., .5), dimension=2)
    if failure_time:
        step.run(history=history, until_step=1)
    snapshot = step.state.snapshot()
    with pytest.raises((ValueError, RuntimeError), match="one bad time input"):
        step.run(history=history)
    assert step.completed_steps == int(bool(failure_time))
    saved = step.state.snapshot()
    for key, values in snapshot["fields"].items():
        np.testing.assert_array_equal(saved["fields"][key], values)
    fail = False
    try:
        retry = step.solve_result(history=history).histories
        for name, expected in reference.items():
            np.testing.assert_allclose(retry[name].values, expected.values, atol=1.e-14, rtol=0)
    finally:
        step.close()


def _driven(law, *, policy="auto", shared=False, callback=None, separate_force=False):
    d = mesh.rectangle((0., 0.), (1., 1.), (1, 4))
    model = models.create(study=studies.dynamic_solid(
        dimension=2, method="newmark", assumption="plane_stress"), mesh=d)
    u = model.field(fields.vector_unknown(d, dim=2))
    model.fix(u, location=mesh.everywhere(), component=1)
    root = model.fix(u, on=mesh.face(d, axis=0, value=0.), component=0)
    end = mesh.face(d, axis=0, value=1.)
    load = model.traction((1., 0.), on=end, amplitude=law)
    young = 1000.*load.scale if shared else 1000.
    k = operators.from_ufl(young*u.trial[0].dx(0)*u.test[0].dx(0)*ufl.dx, name="EA")
    m = operators.from_ufl(10.*ufl.dot(u.trial, u.test)*ufl.dx, name="mass")
    force = operators.from_ufl(u.test[0]*end.measure, name="unit") if separate_force else None
    step = model.step(target=u, K=k, M=m, F=force, dt=.1, steps=2,
                      progress=False, operator_policy=policy, update_load=callback)
    return step, load, root.dirichlet[0].value


def test_shared_amplitude_enforces_operator_refresh_only_when_needed():
    law = amplitudes.tabular([0., .1, .2], [1., 1., 2.])
    with pytest.raises(ValueError, match="AFM-DYNAMICS-OPERATOR-002"):
        _driven(law, policy="reuse", shared=True)
    for shared in (False, True):
        step, _, _ = _driven(law, shared=shared)
        data = _tip(step)
        # At t=0.2 the scalar multiplier has doubled. The last row balances
        # either 1000 u or 2000 u, plus the consistent inertia, against 2 N.
        k = 2000. if shared else 1000.
        residual = k*data["tip.U1"].values[-1] + (10./3.)*data["tip.A1"].values[-1] - 2.
        assert abs(residual) < 1.e-12
        assert step.operator_lifecycle_summary()["time_inputs"]["changes_operator"] is shared


@pytest.mark.parametrize("law", [
    lambda t: 1.,
    amplitudes.Amplitude("custom", lambda t: 1.).scaled(2.).time_shifted(.02),
])
def test_callable_load_is_runnable_but_not_a_checkpoint_identity(tmp_path, law):
    step, _, _ = _driven(law)
    try:
        step.run(until_step=1)
        assert not step.operator_lifecycle_summary()["time_inputs"]["restart_identity_bound"]
        comm = step.state.u.value.function_space.mesh.comm
        path = comm.bcast(str(tmp_path / "anonymous"), root=0)
        with pytest.raises((RuntimeError, ValueError), match="AFM-CHECKPOINT-TIME-001"):
            step.save_checkpoint(path)
    finally:
        step.close()


@pytest.mark.parametrize("field", ("u", "v", "a"))
def test_edited_segment_cannot_continue_with_incompatible_root(field):
    step, _, _ = _driven(amplitudes.constant(1.))
    step.run(until_step=1)
    data = getattr(step.state, field).value.x.array
    saved = data.copy()
    data[:] = .001
    with pytest.raises((ValueError, RuntimeError), match="matching fixed supports"):
        step.run()
    assert step.completed_steps == 1
    data[:] = saved
    step.run()


def test_restored_callback_cannot_override_the_accepted_station(tmp_path):
    from agentfem import time

    law = amplitudes.constant(1.)

    def create(trip):
        def update(t):
            if trip and t > .05 and step.state.u.value.function_space.mesh.comm.rank == 0:
                step.state.u.value.x.array[:] += .01
                support.value = .001

        step, _, support = _driven(law, callback=time.input_update(
            update, name="pulse", identity={"test": 1}, effects="rhs"))
        return step, support

    ref, _ = create(False)
    comm = ref.state.u.value.function_space.mesh.comm
    ref.run(until_step=1)
    path = ref.save_checkpoint(comm.bcast(str(tmp_path / "input"), root=0))
    ref.close()
    target, support = create(True)
    with pytest.raises((ValueError, RuntimeError), match="fixed supports"):
        target.load_checkpoint(path)
    np.testing.assert_array_equal(target.state.u.value.x.array, 0.)
    assert support.value == 0. and target.completed_steps == 0


@pytest.mark.parametrize("target", ["displacement", "support", "load"])
def test_rejected_callback_restores_accepted_motion_support_and_load(target):
    law = amplitudes.tabular([0., .1, .2], [1., 1., 2.])
    reject = True

    def inject(t):
        if t > .15 and reject and comm.rank == 0:
            if target == "support":
                support.value = .001
                return
            if target == "displacement":
                step.state.u.value.x.array[:] += .01
            raise RuntimeError("reject input")

    step, load, support = _driven(law, callback=inject, separate_force=True)
    comm = step.state.u.value.function_space.mesh.comm
    step.run(until_step=1)
    old = step.state.u.value.x.array.copy()
    with pytest.raises((RuntimeError, ValueError), match="fixed supports|reject input"):
        step.run()
    np.testing.assert_array_equal(step.state.u.value.x.array, old)
    assert step.completed_steps == 1
    assert load.scale.value == 1. and support.value == 0.
    reject = False
    step.run()
    reference, _, _ = _driven(law, separate_force=True)
    reference.run()
    for name in ("u", "v", "a"):
        np.testing.assert_allclose(getattr(step.state, name).value.x.array,
                                   getattr(reference.state, name).value.x.array,
                                   rtol=0, atol=1.e-13)
