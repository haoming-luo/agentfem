# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Moving penalty plane: distinguish integrator accuracy from changed inertia."""

import numpy as np
import pytest

from agentfem import amplitudes, boundary_models as bm, mesh, time
from test_response_material_step import problem


def moving_plane(duration, factor, dt, travel, amplitude=None):
    # Unit Hex8, stress-free clock material. The four loaded nodes move
    # together and carry half the physical mass. No deformation hourglass.
    model, u, policy = problem()
    face = mesh.boundary(model.domain, lambda x: np.isclose(x[0], 0.))
    plane = bm.rigid_plane(point=(0., 0., 0.), normal=(1., 0., 0.))
    motion = bm.prescribed_rigid_motion_schedule(
        bm.prescribed_rigid_motion(translation=(travel, 0., 0.)), end_time=duration,
        amplitude=amplitude)
    tool = bm.rigid_body(plane, motion_schedule=motion, name="piston")
    model.add_boundary_model(bm.rigid_contact_pair(face, tool, penalty=100., name="face"))
    active = np.isclose(u.space.tabulate_dof_coordinates()[:, 0], 0.)
    options = {}
    if factor > 1:
        options["mass_scaling"] = time.FixedMassScaling(
            factor=np.where(active, factor, 1.), maximum_added_mass_ratio=.51)
    step = model.step(target=u, element_policy=policy, dt=dt, steps=round(duration/dt),
                      time_increment_ceiling=.001, stress_free_initial_state=True,
                      progress=False, **options)
    return step, active


def piston(duration, factor, dt=.001):
    step, active = moving_plane(duration, factor, dt, .01)
    omega = np.sqrt(200/factor)
    assert 0 < omega*duration < np.pi
    speed = .01/duration
    for n in range(1, 11):
        t = duration*n/10
        step.run(until_step=round(t/dt))
        data, = step.accepted_contact_evidence(name="face")
        reaction = 100*speed/omega*np.sin(omega*t)
        np.testing.assert_allclose(data["contact_force_on_structure"], (reaction, 0., 0.),
                                   rtol=0., atol=1e-4)
        np.testing.assert_allclose(data["contact_force_on_surface"], (-reaction, 0., 0.),
                                   rtol=0., atol=1e-4)
        assert data["contact_motion_work"] == pytest.approx(
            .5*factor*speed**2*(1-np.cos(omega*t)), rel=1e-4)
    if factor > 1:
        assert step.summary()["numerical_inertia"]["added_mass_ratio"] == pytest.approx((factor-1)/2)
    # m u'' = k(Vt - u) up to first separation.
    gap = speed/omega*np.sin(omega*duration)
    v = speed*(1-np.cos(omega*duration))
    work = .5*factor*speed*v
    ux = step.state.u.value.x.array[::3]
    vx = step.state.v.value.x.array[::3]
    np.testing.assert_allclose(ux[~active], 0., atol=1e-14)
    np.testing.assert_allclose(.01-ux[active], gap, atol=1e-6, rtol=0.)
    np.testing.assert_allclose(vx[active], v, rtol=1e-4)
    assert data["potential_energy"] == pytest.approx(50*gap**2, abs=5e-7)
    assert data["contact_motion_work"] == pytest.approx(work, rel=1e-4)
    assert data["friction_dissipation"] == 0.
    kinetic = .25*factor*np.mean(vx[active]**2)
    assert abs(kinetic + data["potential_energy"]-data["contact_motion_work"]) < 1.e-4*work
    return np.array([data["contact_force_on_structure"][0], data["contact_motion_work"], kinetic])


@pytest.mark.parametrize("duration", [.1, .2])
def test_added_mass_changes_even_energy_balanced_contact(duration, record_property):
    ref = piston(duration, 1.)
    small = abs(piston(duration, 1.005)/ref-1)
    large = abs(piston(duration, 2.)/ref-1)
    record_property("relative_change_force_work_kinetic", [small.tolist(), large.tolist()])
    assert np.max(small) < .03
    assert np.max(large) > .10


@pytest.mark.parametrize("factor", [1., 1.5])
def test_separation_and_second_impact_after_free_flight(factor, tmp_path, record_property):
    """A faster tool catches the free face. Each compression lasts pi/omega."""
    dt, switch, end = .0005, .30, .65
    v1, v2 = .01, .04
    travel = v1*switch + v2*(end-switch)
    path = amplitudes.tabular([0., switch, end], [0., v1*switch/travel, 1.])
    mass = factor/2
    omega = np.sqrt(100/mass)
    pulse = np.pi/omega
    catch = switch + v1*(switch-pulse)/(v2-2*v1)
    assert pulse < switch < catch < catch+pulse < end
    first, _ = moving_plane(end, factor, dt, travel, path)
    first.run(until_step=round(switch/dt))
    contact, = first.accepted_contact_evidence(name="face")
    assert contact["active_point_count"] == 0
    checkpoint = first.save_checkpoint(tmp_path/"in-flight")
    step, active = moving_plane(end, factor, dt, travel, path)
    step.load_checkpoint(checkpoint)
    step.run()
    # Use every accepted station, not only the final energy balance.
    history = step.history_records
    t = np.array([row["time"] for row in history])
    assert len(t) >= round(end/dt)
    depth = np.sqrt(np.array([row["contact_potential_energy"] for row in history])/50.)
    exact = np.zeros_like(t)
    for start, speed in [(0., v1), (catch, v2-2*v1)]:
        inside = (t > start) & (t < start+pulse)
        exact[inside] = speed/omega*np.sin(omega*(t[inside]-start))
    edges = np.flatnonzero(np.diff(depth > 0, prepend=False))
    np.testing.assert_allclose(t[edges], [0., pulse, catch, catch+pulse], atol=dt, rtol=0.)
    error = np.max(abs(depth-exact))/exact.max()
    record_property("peak_normalized_depth_error", float(error))
    assert error < 1.e-4
    exit_speed = 2*v2-2*v1
    work = .5*mass*exit_speed**2
    np.testing.assert_allclose(step.state.v.value.x.array[::3][active], exit_speed, rtol=1.e-4)
    assert history[-1]["contact_motion_work"] == pytest.approx(work, rel=1.e-4)
    assert history[-1]["kinetic_energy"] == pytest.approx(work, rel=1.e-4)
    assert abs(history[-1]["energy_balance_error"]) < 1.e-4*work
