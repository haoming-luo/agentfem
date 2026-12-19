# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Uniaxial crushing and sliding: compare a Hex8 against the symmetric half mass."""
import numpy as np
import pytest
from dolfinx import mesh as dm
from mpi4py import MPI
from scipy.integrate import solve_ivp

from agentfem import boundary_models as bm, constitutive, elements, fields, mesh, models, studies, time
from agentfem.constitutive.user_material import MaterialStateSchema, MaterialStateVariable


def crush_law():
    schema = MaterialStateSchema("crush", (MaterialStateVariable("peak_compression"),))

    def update(request):
        old = request.state_old[:, 0]
        before = 1. - request.deformation_gradient_old[:, 0, 0]
        now = 1. - request.deformation_gradient_new[:, 0, 0]
        peak = np.maximum(old, now)
        # Uniaxial path: compressive stress reaches 0.1 at strain .0025.
        # Damage reduces the secant modulus and does not heal on unloading.
        modulus = .1/np.maximum(peak, .0025)
        stress = np.zeros((len(now), 3, 3))
        stress[:, 0, 0] = -modulus*now
        stored = .5*modulus*now**2
        prior = .05*before**2/np.maximum(old, .0025)
        loss = .05*(np.maximum(peak, .0025)-np.maximum(old, .0025))
        return constitutive.ExplicitMaterialBatchOutput(
            stress, peak[:, None], schema, stored-prior+loss,
            stored_energy_density=stored, dissipation_density_increment=loss)

    return constitutive.explicit_user_material(state_schema=schema, update=update,
        density=1., identity={"law": "uniaxial-crush", "revision": 1})


def reference(duration, factor, stations):
    # Both tools translate along +Y and advance inwards along X.
    # The two faces slide at the Coulomb limit throughout; no shear strain.
    vx, vy = .008/duration, .03/duration
    mass = factor/2

    def rate(t, state):
        x, u, v, friction, work = state
        normal = 100*(vx*t-x)
        slip_rate = vy-v-.2*100*(vx-u)/200
        assert slip_rate > 0 and normal >= -1e-10 and u >= -1e-10
        return (u, (normal-min(80*x, .1))/mass, .2*normal/mass,
                .2*normal*slip_rate, normal*(vx+.2*vy))

    sol = solve_ivp(rate, (0., duration), np.zeros(5), t_eval=stations,
                    rtol=1e-11, atol=1e-14, max_step=duration/200)
    assert sol.success
    x, u, v, friction, work = sol.y
    gap = vx*stations-x
    loss = .05*np.maximum(2*x-.0025, 0.)
    return np.column_stack((100*gap, gap, 2*x, loss, 2*friction, 2*work, mass*(u*u+v*v)))


def press(duration, factor, dt, *, local=False, units=None, **options):
    domain = dm.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=dm.CellType.hexahedron)
    model = models.create(study=studies.dynamic_solid(dimension=3), mesh=domain, units=units)
    u = model.field(fields.displacement(domain))
    model.material(crush_law())
    for side in (0, 1):
        direction = 1-2*side
        face = mesh.boundary(domain, lambda x, side=side: np.isclose(x[0], side), name=f"side{side}")
        plane = bm.rigid_plane(point=(side, 0., 0.), normal=(direction, 0., 0.))
        motion = bm.prescribed_rigid_motion_schedule(bm.prescribed_rigid_motion(
            translation=(direction*.008, .03, 0.)), end_time=duration)
        tool = bm.rigid_body(plane, motion_schedule=motion, name=f"platen{side}")
        model.add_boundary_model(bm.rigid_contact_pair(face, tool, penalty=100.,
            friction_coefficient=.2, tangential_penalty=200., name=f"contact{side}"))
    policy = elements.uniform_strain_hex8(hourglass_modulus=1., hourglass_scale=.1,
                                          kinematics="finite_strain")
    factors = factor
    if local:
        left = np.isclose(u.space.tabulate_dof_coordinates()[:, 0], 0.)
        factors = np.where(left, factor, 1.)
    opts = {} if factor == 1 else {"mass_scaling": time.FixedMassScaling(
        factor=factors, maximum_added_mass_ratio=.51)}
    count = round(duration/dt)
    step = model.step(target=u, element_policy=policy, dt=dt, steps=count,
                      time_increment_ceiling=dt, stress_free_initial_state=True, progress=False, **opts, **options)
    return step


def observe(step, duration, dt, factor):
    count = round(duration/dt)
    rows = []
    for i in range(1, 21):
        step.run(until_step=count*i//20)
        pairs = sorted(step.accepted_contact_evidence(), key=lambda item: item["name"])
        a, b = pairs
        force = a["contact_force_on_structure"][0]
        assert all(p["sliding_point_count"] > 0 for p in pairs)
        np.testing.assert_allclose(a["contact_force_on_structure"], (force, .2*force, 0.), atol=1e-10)
        np.testing.assert_allclose(b["contact_force_on_structure"], (-force, .2*force, 0.), atol=1e-10)
        fields_at_step = step.accepted_material_fields()
        peak = fields_at_step["state"][0, 0]
        compression = 1.-fields_at_step["deformation_gradient"][0, 0, 0]
        elastic = -.5*compression*fields_at_step["cauchy_stress"][0, 0, 0]
        internal = step.material_residual.internal_work
        loss = internal-elastic
        assert loss == pytest.approx(.05*max(peak-.0025, 0.), abs=1.e-12)
        v = step.state.v.value.x.array
        kinetic = factor/16*np.dot(v, v)
        friction = sum(p["friction_dissipation"] for p in pairs)
        work = sum(p["contact_motion_work"] for p in pairs)
        balance = kinetic + internal + friction + sum(p["potential_energy"] for p in pairs)
        assert abs(work-balance) < 2e-5
        rows.append((force, a["maximum_penetration"], peak, max(loss, 0.),
                     friction, work, kinetic))
    return np.array(rows)


@pytest.mark.parametrize("duration", [.1, .2])
def test_sliding_crush_against_half_mass(duration, record_property):
    dt = .00025
    stations = duration*np.linspace(.05, 1., 20)
    histories = []
    for factor in (1., 1.005, 1.5):
        expected = reference(duration, factor, stations)
        step = press(duration, factor, dt)
        actual = observe(step, duration, dt, factor)
        relative = abs(actual-expected).max(axis=0)/abs(expected).max(axis=0)
        # Friction work uses the end-of-step traction; check its convergence below.
        assert np.all(relative < [1e-5, 1e-5, 1e-5, 5e-5, .003, 1e-5, 1e-5])
        np.testing.assert_array_equal(actual[:, 3] > 1e-12, expected[:, 3] > 1e-12)
        histories.append(actual)
        if factor == 1.:
            fine = observe(press(duration, factor, dt/2), duration, dt/2, factor)
            assert abs(fine[:, 4]-expected[:, 4]).max() < .55*abs(actual[:, 4]-expected[:, 4]).max()
    baseline, small, large = histories
    changes = [abs(x-baseline).max(axis=0)/abs(baseline).max(axis=0) for x in (small, large)]
    record_property("mass_response_changes", [item.tolist() for item in changes])
    assert changes[0].max() < .02
    assert changes[1][3] > .1


def test_uniform_inertia_and_loading_time_similarity(record_property):
    """At matched travel, scaling mass by a² and time by a leaves m x'' unchanged."""
    duration, dt = .1, .00025
    a = np.sqrt(1.5)
    baseline = observe(press(duration, 1., dt), duration, dt, 1.)
    slower = press(duration*a, 1.5, dt*a)
    scaled = observe(slower, duration*a, dt*a, 1.5)
    # Include post-onset samples. Compare all seven channels, including sliding
    # dissipation and kinetic energy; never rescale the forces after solving.
    assert 0 < np.count_nonzero(baseline[:, 3] > 1.e-12) < len(baseline)
    error = np.max(abs(scaled-baseline), axis=0)/np.max(abs(baseline), axis=0)
    record_property("travel_matched_similarity_error", error.tolist())
    assert np.max(error) < 1.e-9


def test_friction_transfer_and_unsupported_scaling(tmp_path):
    dt = .00025
    step = press(.1, 1.005, dt)
    step.run(until_step=360)
    checkpoint = step.save_checkpoint(tmp_path/"sliding")
    step.run()
    restored = press(.1, 1.005, dt)
    restored.load_checkpoint(checkpoint)
    restored.run()
    assert restored.accepted_contact_evidence() == step.accepted_contact_evidence()
    np.testing.assert_array_equal(restored.accepted_material_fields()["state"],
                                  step.accepted_material_fields()["state"])
    with pytest.raises(NotImplementedError, match="tangential stiffness"):
        press(.1, 1., dt, mass_scaling=time.InitialMassScaling(
            target_increment=dt, reference_modulus=40., maximum_added_mass_ratio=.5))
    with pytest.raises(NotImplementedError, match="full Gauss"):
        press(.1, 1., dt, contact_trace_policy=bm.RigidContactTracePolicy(
            integration="nodal_lumped", coalesce_nodes=True))


def two_face_reference(duration, factor, stations):
    """Two faces with mean translation and tilt; integrate independently in time."""
    masses = np.array([factor, 1.])/2
    vx, vy = .008/duration, .03/duration
    sign = np.array([1., -1.])
    eta = np.array([[-1.], [1.]])/np.sqrt(3.)

    def rate(t, state):
        # u(eta) = mean + eta * tilt on each face. Unlike uniform scaling,
        # unequal tangential travel gives P_xy = -sigma_xx * F_yx.
        x, y, a, b, u, v, da, db = state[:16].reshape(8, 2)
        normal = 100*(vx*t-sign*(x+eta*a))
        slip = vy-v-eta*db-.2*100*(vx-sign*(u+eta*da))/200
        # No unloading or loss of sliding contact on this reference path.
        assert sign@u >= -1e-10 and normal.min() >= -1e-10 and slip.min() > 0.
        q = min(40*(sign@x), .1)
        pressure = normal.mean(axis=0)
        moment = (normal*eta).mean(axis=0)
        # For unit depth the affine-corrected hourglass energy is
        # 0.1 times the squared difference of the two tilt vectors.
        force = np.array([sign*(pressure-q*(1+b.sum())), .2*pressure,
                          sign*moment+q*(sign@y)-.2*sign*(sign@a),
                          .2*moment-.2*sign*(sign@b)])
        return np.r_[state[8:16], (force/masses).ravel(), .1*(normal*slip).sum(),
                     pressure.sum()*(vx+.2*vy)]

    sol = solve_ivp(rate, (0., duration), np.zeros(18), t_eval=stations,
                    events=lambda t, state: sign@state[:2]-.0025,
                    rtol=1e-11, atol=1e-14, max_step=duration/200)
    assert sol.success
    gap = vx*stations-sign[:, None]*sol.y[:2]
    maximum = gap+abs(sol.y[4:6])/np.sqrt(3.)
    peak = sign@sol.y[:2]
    kinetic = .5*masses@np.square(sol.y[8:16].reshape(4, 2, -1)).sum(axis=0)
    onset, = sol.t_events[0]
    return np.column_stack((100*gap.T, maximum.T, peak, .05*np.maximum(peak-.0025, 0.),
                            sol.y[16:].T, kinetic)), onset


def local_response(duration, factor, dt):
    step = press(duration, factor, dt, local=True)
    if factor != 1.:
        assert step.summary()["numerical_inertia"]["added_mass_ratio"] == pytest.approx((factor-1)/2)
    rows = []
    for i in range(1, 21):
        step.run(until_step=round(duration/dt)*i//20)
        pair = sorted(step.accepted_contact_evidence(), key=lambda p: p["name"])
        assert all(p["sliding_point_count"] > 0 for p in pair)
        forces = [s*p["contact_force_on_structure"][0] for p, s in zip(pair, (1, -1), strict=True)]
        peak = step.accepted_material_fields()["state"][0, 0]
        row = step.history_records[-1]
        loss = step.material_residual.internal_work - .5*peak*min(40*peak, .1)
        rows.append((*forces, *(p["maximum_penetration"] for p in pair), peak, loss,
                     sum(p["friction_dissipation"] for p in pair),
                     sum(p["contact_motion_work"] for p in pair), row["kinetic_energy"]))
    # Only for this monotone law: work at initiation is exactly the elastic
    # triangle. Use the full accepted history, not just the 20 curve samples.
    history = step.history_records
    first = next(i for i, r in enumerate(history) if r["material_internal_work"] > .5*.1*.0025)
    assert first > 0
    return np.array(rows), (history[first-1]["time"], history[first]["time"])


@pytest.mark.parametrize("duration", [.1, .2])
def test_local_scaling_against_two_face_dynamics(duration, record_property):
    # Equal tool positions across both rates; each change starts from rest.
    stations = duration*np.linspace(.05, 1., 20)
    dt = .00025
    histories = []
    for factor in (1., 1.005, 1.5):
        expected, onset = two_face_reference(duration, factor, stations)
        actual, interval = local_response(duration, factor, dt)
        assert interval[0] <= onset <= interval[1]
        record_property(f"onset_{factor}", [list(interval), float(onset)])
        error = abs(actual-expected).max(axis=0)/abs(expected).max(axis=0)
        assert np.all(error < [1e-5]*5 + [5e-5, .003, 1e-5, 1e-5]), error
        np.testing.assert_array_equal(actual[:, 5] > 1e-12, expected[:, 5] > 1e-12)
        if factor == 1.005:
            fine, bracket = local_response(duration, factor, dt/2)
            assert bracket[0] <= onset <= bracket[1]
            assert interval[0] <= bracket[0] < bracket[1] <= interval[1]+1e-14
            assert abs(fine[:, 6]-expected[:, 6]).max() < .55*abs(actual[:, 6]-expected[:, 6]).max()
        histories.append(actual)
    base, small, large = histories
    changes = [abs(x-base).max(axis=0)/abs(base).max(axis=0) for x in (small, large)]
    record_property("local_mass_changes", [c.tolist() for c in changes])
    assert changes[0].max() < .02
    assert changes[1][5] > .1
