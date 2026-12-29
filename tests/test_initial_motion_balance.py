# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check initial dynamics against a single exact semidiscrete axial mode."""
import numpy as np
import pytest
import ufl

from agentfem import amplitudes, fields, mesh, models, operators, results, state, studies


def _strip(*, start=None, method="newmark", extension=0., support=0.,
           offset=0., supplied=None, update=None):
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
