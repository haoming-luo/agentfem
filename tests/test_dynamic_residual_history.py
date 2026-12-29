# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from dolfinx import mesh as dm
from mpi4py import MPI

from agentfem import amplitudes, constitutive, constraints, fields, mesh, models, operators, results, studies


def _strip(comm=MPI.COMM_SELF, *, applied=0.):
    # One element across the imposed extension: u_x = x t² is exact, ν=0.
    domain = dm.create_unit_square(comm, 1, 4)
    model = models.create(mesh=domain, study=studies.dynamic_solid(
        dimension=2, assumption="plane_stress", method="explicit"))
    u = model.field(fields.displacement(domain, degree=1))
    model.material(constitutive.isotropic_elastic(young=100., poisson=0., density=2.))
    left = mesh.boundary(domain, lambda x: np.isclose(x[0], 0), name="left")
    right = mesh.boundary(domain, lambda x: np.isclose(x[0], 1), name="right")
    model.constraint(constraints.fixed_component(u, 0, on=left))
    model.constraint(constraints.time_dependent_component_dirichlet(
        u, 0, on=right, amplitude=amplitudes.Amplitude("travel", lambda t: t*t)))
    if applied:
        model.traction((applied, 0.), on=right)
    return model.step(target=u, dt=.001, steps=4, progress=False), left, right


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires distributed motion")
def test_parallel_observers_agree_before_binding_and_can_retry():
    comm = MPI.COMM_WORLD
    step, _, _ = _strip(comm)
    tip = results.probe_history("ux", field="U", component=0, at=(1., .5))
    for channels in ((tip,) if comm.rank == 0 else (),
                     (tip,) if comm.rank == 0 else (results.history("ux", lambda s, t: 0.),)):
        with pytest.raises(RuntimeError, match="across MPI ranks"):
            step.solve_result(history=channels)
        assert not step.completed_steps and not step.history_records
    with pytest.raises(ValueError, match="serial"):
        step.run(on_frame=(lambda info: None) if comm.rank == 0 else None)
    assert not step.completed_steps
    solution = step.solve_result(history=(tip,))
    path = solution.histories["ux"]
    np.testing.assert_allclose(path.values, np.asarray(path.abscissa)**2, atol=1.e-14)


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="collective history binding")
def test_resumed_probe_can_be_rebuilt_on_only_one_rank():
    comm = MPI.COMM_WORLD
    step, _, _ = _strip(comm)

    def tip():
        return results.probe_history("ux", field="U", component=0, at=(1., .5))

    original = tip()
    step.run(history=(original,), until_step=1)
    result = step.solve_result(history=(tip() if comm.rank else original,))
    curve = result.histories["ux"]
    np.testing.assert_allclose(curve.values, np.asarray(curve.abscissa)**2, atol=1.e-14)


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="rank-local observation failure")
@pytest.mark.parametrize("stride", [1, 3])
def test_one_bad_group_reading_fails_collectively_before_next_probe(stride):
    comm = MPI.COMM_WORLD
    step, _, _ = _strip(comm)
    step.history_every = stride

    def observe(s, t):
        return {"signal": np.nan if s.completed_steps == 1 and not comm.rank else t}

    group = results.history_group(observe, units={"signal": "s"})
    tip = results.probe_history("ux", field="U", component=0, at=(1., .5))
    with pytest.raises(RuntimeError, match=r"rank 0.*signal.*finite"):
        step.run(history=(*group, tip))
    assert step.completed_steps == 1
    assert group.maximum["signal"] == 0.


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="one callback versus two")
def test_same_channel_names_do_not_imply_the_same_collective_groups():
    comm = MPI.COMM_WORLD
    step, _, _ = _strip(comm)
    channel = results.history_group
    coupled = channel(lambda s, t: {"x": t, "y": t}, units={"x": "s", "y": "s"})
    first = channel(lambda s, t: {"x": t}, units={"x": "s"})
    second = channel(lambda s, t: {"y": t}, units={"y": "s"})
    with pytest.raises(RuntimeError, match="across MPI ranks"):
        step.run(history=coupled if comm.rank == 0 else (*first, *second))
    assert step.completed_steps == 0 and not step.history_records


def test_signed_boundary_residual_is_not_the_inertial_reaction(monkeypatch):
    step, left, right = _strip(MPI.COMM_WORLD)
    tagged = mesh.tagged_boundary_region(right.domain, right.facet_tags, tag=right.tag, name="end")
    history = tuple(results.dynamic_residual_history(
        name, on=boundary, component=i, unit="N/m", initial=0.)
        for name, boundary, i in (("fixed", left, 0), ("moving", tagged, 0), ("shear", right, 1)))
    calls = []
    assemble = operators.assemble_vector

    def counted(op, *args, **kwargs):
        if op is step.residual:
            calls.append(op)
        return assemble(op, *args, **kwargs)

    monkeypatch.setattr(operators, "assemble_vector", counted)
    result = step.solve_result(history=history)
    assert len(calls) == step.steps
    expected = 100. * (np.arange(5) * step.dt)**2
    for name, values in (("fixed", -expected), ("moving", expected), ("shear", 0.)):
        channel = result.histories[name]
        np.testing.assert_allclose(channel.values, values, rtol=1e-12, atol=1e-14)
        assert channel.unit == "N/m"
    # Right edge carries half the mass and prescribed acceleration 2.
    points, a = results.nodal_values(step.state.a)
    mass = step.integrator.mass.mass[:a.size].reshape(a.shape)
    end = np.isclose(points[:, 0], 1)
    inertia = right.domain.comm.allreduce(float(mass[end, 0] @ a[end, 0]))
    assert inertia == pytest.approx(2.)
    assert result.histories["moving"].values[-1] != pytest.approx(expected[-1] + inertia)
    if right.domain.comm.rank == 0:
        step.integrator.last_residual_owned = None
    with pytest.raises(ValueError, match="residual"):
        history[1].evaluate_transient(step, step.steps * step.dt)


def test_initial_value_and_cache_are_never_inferred():
    step, _, face = _strip(applied=2.5)
    observation = results.dynamic_residual_history
    with pytest.raises(ValueError, match="initial"):
        step.run(history=(observation("end", on=face, component=0),))
    other = mesh.boundary(dm.create_unit_square(MPI.COMM_SELF, 1, 4),
                          lambda x: np.isclose(x[0], 1), name=face.name)
    missing = mesh.boundary(face.domain, lambda x: np.isclose(x[0], 2), name="missing")
    for on, component in ((other, 0), (missing, 0), (face, 2), (face, -1), (face, True)):
        with pytest.raises(ValueError):
            step.run(history=(observation("end", on=on, component=component, initial=0.),))
    assert step.completed_steps == 0
    request = observation("end", on=face, component=0, initial=-2.5)
    step.run(history=(request,), until_step=1)
    assert step.history_records[0]["end"] == -2.5
    assert request.summary()["initial"] == -2.5
    assert step.history_records[1]["end"] == pytest.approx(100. * step.dt**2 - 2.5)
    with pytest.raises(ValueError, match="current"):
        request.evaluate_transient(step, 0.)
    for invalid in (None, np.zeros(1), np.full_like(step.state.u.x.array, np.nan)):
        step.integrator.last_residual_owned = invalid
        with pytest.raises(ValueError, match="residual"):
            request.evaluate_transient(step, step.dt)


def test_boundary_binding_is_reused_across_a_rejected_trial(monkeypatch):
    from agentfem.kernel import dofs

    step, _, face = _strip()
    request = results.dynamic_residual_history("end", on=face, component=0, initial=0.)
    step.run(history=(request,), until_step=1)
    monkeypatch.setattr(dofs, "locate_component_dofs", lambda *args: pytest.fail("rebound"))
    with monkeypatch.context() as patch:
        def reject(*args):
            raise RuntimeError("rejected force trial")

        patch.setattr(operators, "assemble_vector", reject)
        with pytest.raises(RuntimeError, match="rejected force trial"):
            step.run(until_step=2)
    assert step.completed_steps == 1
    assert request.evaluate_transient(step, step.dt) == step.history_records[-1]["end"]
    step.run()
    assert len(step.history_records) == 5
    assert step.history_records[-1]["end"] == pytest.approx(100. * (4 * step.dt)**2)
