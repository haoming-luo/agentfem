# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Frictionless end press: rate, step, and equilibrium controls before static release."""
import pytest
import numpy as np
import ufl
from dolfinx import fem, mesh as dxmesh
from mpi4py import MPI
from agentfem import amplitudes, mesh, models, operators, studies, constitutive
from agentfem.time._shell_dynamics import PlanarShellDynamics


def bend(*, penalty=80.):
    grid = mesh.mapped_grid(axes=([0., .5, 1.], [0., 1.]),
                            mapping=lambda xy: np.vstack((xy, 0*xy[0])),
                            cell_type="quadrilateral", comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"), mesh=grid)
    model.material(constitutive.Hill48Plasticity(
        young=1000., poisson=0., plastic_strain=(0., 1.), yield_stress=(15., 215.),
        ratios=(1.,)*6))
    h = .4
    shell = operators.plastic_shell(model, thickness=h, layers=5)
    W = shell.state.function_space
    domain = W.mesh
    left = dxmesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0.))
    right = dxmesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 1.))
    locked = [fem.locate_dofs_topological(W, 1, left)]
    for part, axis in ((0, 1), (1, 0), (1, 2)):
        locked.append(np.asarray(W.sub(part).sub(axis).collapse()[1]).ravel())
    fixed = np.unique(np.concatenate(locked)).astype(np.int32)
    tags = dxmesh.meshtags(domain, 1, np.sort(right), np.ones(len(right), np.int32))
    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)(1)
    travel = fem.Constant(domain, 0.)
    face = shell.face_position(signed_offset=h/2)
    overlap = ufl.max_value(face[2] - h/2 + travel, 0.)
    k = penalty
    work = -ufl.derivative(.5*k*overlap**2*ds, shell.state, ufl.TestFunction(W))
    load = fem.form(k*overlap*ds)
    tip = fem.form(ufl.split(shell.state)[0][2]*ds)
    return shell, fixed, travel, work, load, tip


def equilibrium(shell, fixed, work):
    W = shell.state.function_space
    bc = fem.dirichletbc(fem.Function(W), fixed)
    opts = {"snes_atol": 1.e-10, "snes_rtol": 1.e-10, "ksp_type": "preonly", "pc_type": "lu"}
    shell.solve_increment(work, [bc], time=shell.accepted_time+1., dt=1., options=opts)


def layers(shell):
    return np.stack([a.committed["equivalent_plastic_strain"].values.copy()
                     for a in shell.section.layers])


def test_lumped_inertia_and_contact_spectrum(record_property):
    shell, fixed, travel, work, _, _ = bend()
    step = PlanarShellDynamics(shell, work, density=1000., fixed=fixed)
    np.testing.assert_allclose(step.mass[~step.rotations].sum(), 3*400.)
    np.testing.assert_allclose(step.mass[step.rotations].sum(), 3*400.*.4**2/12)
    before = shell.section.snapshot()
    K = fem.form(shell._equilibrium_forms(work)[1])
    # One-sided tangent at first touch. Not a nonlinear stability certificate.
    for side in (-1.e-8, 1.e-8):
        travel.value = side
        screen = step.initial_tangent_screen(dt=.1)
        assert shell.accepted_time == 0
        for key, value in shell.section.snapshot().items():
            np.testing.assert_array_equal(value, before[key])
        shell.refresh(time=.1, dt=.1)
        A = fem.assemble_matrix(K)
        m = np.sqrt(step.mass[step.free])
        B = A.to_scipy().toarray()[step.free, :][:, step.free]/np.outer(m, m)
        np.testing.assert_allclose(B, B.T, atol=1e-10)
        ev = np.linalg.eigvalsh(B)
        assert ev[0] > 0 and 2/np.sqrt(ev[-1]) > .3
        row_bound = np.max(np.sum(abs(B), axis=1))
        assert ev[-1] <= screen.spectral_radius_upper_bound <= row_bound
        assert .2 < screen.selected < 2/np.sqrt(ev[-1])
        record_property("open" if side < 0 else "touch",
                        [float(2/np.sqrt(ev[-1])), float(.8*2/np.sqrt(row_bound)), screen.selected])
        shell.section.rollback()


def test_contact_can_control_the_frozen_increment():
    shell, fixed, travel, work, _, _ = bend(penalty=8000.)
    step = PlanarShellDynamics(shell, work, density=1000., fixed=fixed)
    travel.value = -1.e-8
    opened = step.initial_tangent_screen(dt=.1)
    travel.value = 1.e-8
    closed = step.initial_tangent_screen(dt=.1)
    # Uniform vertical translation of the two end nodes has at least
    # k / (2 * 50) = 80 squared frequency from the tool alone.
    assert closed.spectral_radius_upper_bound >= 80.
    assert closed.selected < .2 < opened.selected
    assert shell.accepted_time == 0.


def test_reject_extra_rotation_axes_and_stale_state():
    s, fixed, travel, work, _, _ = bend()
    with pytest.raises(ValueError, match="rotation axis"):
        PlanarShellDynamics(s, work, density=1000., fixed=fixed[:0])
    step = PlanarShellDynamics(s, work, density=1000., fixed=fixed)
    step.advance(.1)
    with pytest.raises(ValueError, match="initial state"):
        step.initial_tangent_screen(dt=.1)
    with pytest.raises(ValueError, match="advances time"):
        step.advance(1.e-22)
    travel.value = .01
    with pytest.raises(RuntimeError, match="before removing"):
        step.check_release(work=1., force_scale=1., length=1.)
    s.state.x.array[0] = .02
    with pytest.raises(RuntimeError, match="outside"):
        step.advance(.1)


def test_failed_trial_does_not_change_motion_or_layers(monkeypatch):
    s, fixed, travel, work, _, _ = bend()
    step = PlanarShellDynamics(s, work, density=1000., fixed=fixed)
    travel.value = .01
    step.advance(.1)
    # First force on the undeformed end is k*d = .8. Each corner has
    # mass rho*h*area/4 = 50. Velocity at step 1 is a half kick.
    np.testing.assert_allclose(step.kinetic, 2*.5*50*(.05*.4/50)**2, rtol=1e-12)
    assert np.count_nonzero(step.integrator.state.a.x.array) == 2
    before = s.section.snapshot()
    fields = step.integrator.state
    q = [v.x.array.copy() for v in (fields.u, fields.v, fields.a)]
    with monkeypatch.context() as m:
        def fail(_):
            raise RuntimeError("failed after layer update")
        m.setattr(step.integrator, "solve_acceleration", fail)
        with pytest.raises(RuntimeError, match="after layer"):
            step.advance(.1)
    assert s.accepted_time == .1
    np.testing.assert_array_equal(s.state.x.array, q[0])
    for v, old in zip((fields.u, fields.v, fields.a), q):
        np.testing.assert_array_equal(v.x.array, old)
    for k, v in s.section.snapshot().items():
        np.testing.assert_array_equal(v, before[k])
    step.advance(.1)
    assert s.accepted_time == .2


def press(duration, dt, directory):
    shell, fixed, travel, work, load, tip = bend()
    step = PlanarShellDynamics(shell, work, density=1000., fixed=fixed, damping=.08)
    ramp = amplitudes.quintic_step(end_value=.15, end_time=duration)
    hold = 80. if duration >= 160. else 0.
    x = force = energy = peak = 0.
    curve = []
    for i in range(1, round((duration+hold)/dt)+1):
        d = ramp(i*dt)
        travel.value = d
        step.advance(dt)
        p = fem.assemble_scalar(load)
        energy += .5*(p+force)*(d-x)
        x, force = d, p
        peak = max(peak, p)
        if i <= round(duration/dt):
            curve.append((d, p, layers(shell)))
    ratios = step.check_release(work=energy, force_scale=peak, length=1.)
    identity = f"bend:{duration}:{dt}:{hold}"
    path = directory/f"peak-{duration}-{dt}.json"
    shell.save(path, path_identity=identity)
    dst, fixed, travel, work, load, tip = bend()
    dst.load(path, path_identity=identity)
    assert shell.accepted_time == dst.accepted_time
    np.testing.assert_array_equal(dst.state.x.array, shell.state.x.array)
    restored = dst.section.snapshot()
    for key, value in shell.section.snapshot().items():
        np.testing.assert_array_equal(value, restored[key])
    # New tool at zero travel: no carried inertia, load, or viscous traction.
    equilibrium(dst, fixed, work)
    assert fem.assemble_scalar(load) == 0.
    return curve, energy, step.dissipation, ratios, fem.assemble_scalar(tip), layers(dst)


def test_fast_contact_rejected(tmp_path):
    with pytest.raises(ValueError, match="not equilibrated"):
        press(3., .1, tmp_path)
    assert not list(tmp_path.iterdir())


def test_contact_bend_to_static_release(tmp_path, record_property):
    shell, fixed, travel, work, load, tip = bend()
    stations = np.linspace(0., .15, 161)
    forces = [0.]
    history = [layers(shell)]
    for d in stations[1:]:
        travel.value = d
        equilibrium(shell, fixed, work)
        forces.append(fem.assemble_scalar(load))
        history.append(layers(shell))
    reference_work = np.sum(.5*(np.array(forces[1:])+forces[:-1])*np.diff(stations))
    travel.value = 0.
    equilibrium(shell, fixed, work)
    residual = fem.assemble_scalar(tip)
    assert residual < -.01 and fem.assemble_scalar(load) == 0.
    scale = np.max(history)
    assert scale > .01
    record_property("static", [max(forces), float(reference_work), residual, float(scale)])
    history = np.array(history)
    onset = (history.reshape(161, 5, -1).max(axis=2) > 1.e-9)
    for duration, dt in ((320, .2), (640, .2), (320, .1)):
        curve, energy, loss, ratios, end, strain = press(duration, dt, tmp_path)
        travel_values, reactions, peeq = zip(*curve)
        # Compare each stored layer at matched tool position, not step index.
        u = np.r_[0., travel_values]
        data = np.stack([history[0], *peeq])
        indices = np.searchsorted(u, stations[1:]).clip(1, len(curve))
        alpha = (stations[1:] - u[indices-1]) / (u[indices] - u[indices-1])
        matched = data[indices-1] + alpha.reshape((-1,)+(1,)*(data.ndim-1))*(
            data[indices] - data[indices-1])
        yielded = matched.reshape(160, 5, -1).max(axis=2) > 1.e-9
        np.testing.assert_array_equal(yielded.any(axis=0), onset.any(axis=0))
        np.testing.assert_allclose(yielded.argmax(axis=0), onset[1:].argmax(axis=0), atol=1)
        force_err = np.max(np.abs(np.interp(stations[1:], travel_values, reactions)
                                  - forces[1:]))/max(forces)
        layer_err = np.max(np.abs(matched-history[1:]))/scale
        released_err = np.max(np.abs(strain-layers(shell)))/scale
        errors = [force_err, layer_err, released_err, abs(energy/reference_work-1),
                  loss/energy, abs(end/residual-1)]
        record_property(f"press_{duration}_{dt}", [*ratios, *map(float, errors)])
        assert max(errors[:4]) < .02, errors
        assert max(errors[4:]) < .01, errors
