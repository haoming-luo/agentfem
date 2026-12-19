# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Moving penalty plane: distinguish integrator accuracy from changed inertia."""

import numpy as np
import pytest

from agentfem import boundary_models as bm, mesh, time
from test_response_material_step import problem


def piston(duration, factor, dt=.001):
    # Unit Hex8, stress-free clock material. The four loaded nodes move
    # together and carry half the physical mass. No deformation hourglass.
    model, u, policy = problem()
    face = mesh.boundary(model.domain, lambda x: np.isclose(x[0], 0.))
    plane = bm.rigid_plane(point=(0., 0., 0.), normal=(1., 0., 0.))
    motion = bm.prescribed_rigid_motion_schedule(
        bm.prescribed_rigid_motion(translation=(.01, 0., 0.)), end_time=duration)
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
    if options:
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
