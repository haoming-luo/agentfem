# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Sliding history under prescribed tool motion on a fixed one-point shell."""
import numpy as np
import pytest

from test_reduced_director_shell import DT, RECT, THICKNESS, _press, _require_native_q4, _shell  # noqa: F401

pytestmark = pytest.mark.usefixtures("_require_native_q4")


def _fixed_tool(xyz, tri, path, mu=.2, *, thickness_mode="fixed_nominal", **options):
    from agentfem import amplitudes as amp, boundary_models as bm, interactions
    t = np.arange(len(path))*DT
    motion = tuple(amp.tabular(t, v) for v in np.asarray(path).T)
    law = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(1000.),
        friction=bm.penalty_coulomb_friction_law(mu, 500.))
    surface = bm.triangulated_rigid_surface(vertices=xyz, triangles=np.asarray(tri, np.int32),
                                            name="top")
    pair = law.shell_surface(surface, side="top", name="top", rim="leave", translation=motion,
                             thickness_mode=thickness_mode)
    return _shell(fixed=np.ones((4, 6), bool), tools=(pair,), **options)


@pytest.mark.parametrize("mode", ["fixed_nominal", "isochoric"])
def test_trapezoid_constant_pressure_and_inertia_act_at_area_centroid(mode):
    # Rectangle + triangle of equal height. A corner average puts the
    # resultant at (3/4, 1/2) instead of the true centroid (7/9, 4/9).
    from test_reduced_director_shell import RHO
    x = np.array([[0., 0., 0.], [2., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    tool = RECT*5
    tool[:, 2] = THICKNESS/2
    centre = [7./9, 4./9, 0.]
    area = 1.5
    for corners in (x, np.roll(x, 1, axis=0)):
        step = _fixed_tool(tool, [[2, 1, 0], [3, 2, 0]], [[0.]*3, [0., 0., -.005]],
                           mu=0., x=corners, thickness_mode=mode)
        step.advance(1)
        r = step.state.contacts["top"]
        force = np.array([0., 0., -5.*area])
        np.testing.assert_allclose(r["force"], force, atol=1.e-13)
        np.testing.assert_allclose(r["moment"], np.cross(centre, force), atol=1.e-13)
        for weights, scale in zip(step.mass.T, [RHO*THICKNESS, RHO*THICKNESS**3/12]):
            assert weights.sum() == pytest.approx(scale*area)
            np.testing.assert_allclose(weights @ corners, scale*area*np.asarray(centre))


def test_first_touch_only_accumulates_slip_after_gap_closes():
    xyz = RECT*5
    xyz[:, 2] = THICKNESS/2 + .004
    for mid in ([], [[.0008, 0., -.004]]):
        path = [[0., 0., 0.], *mid, [.001, 0., -.005]]
        s = _fixed_tool(xyz, [[2, 1, 0], [3, 2, 0]], path)
        s.advance(len(path)-1)
        r = s.state.contacts["top"]
        # Only the last fifth of the tool travel is in contact, area = 2.
        np.testing.assert_allclose(r["force"], [.2, 0., -2.], atol=1.e-12)
        assert r["friction_dissipation"] == 0.


def test_open_rim_entry_begins_a_new_spring():
    xyz = np.array([[x, y, THICKNESS/2] for x, y in
                    [(1.001, -2.), (2., -2.), (2., 2.), (1.001, 2.)]])
    path = [[0., 0., 0.], [-.002, 0., -.005], [-.003, 0., -.005]]
    step = _fixed_tool(xyz, [[2, 1, 0], [3, 2, 0]], path)
    # Crossing the free edge has no previous surface projection.
    for fx in (0., -.5):
        step.advance(1)
        r = step.state.contacts["top"]
        np.testing.assert_allclose(r["force"], [fx, 0., -5.], atol=1.e-12)
        assert r["friction_dissipation"] == 0.


def test_release_clears_stick_and_books_stored_energy_once(tmp_path):
    step = _press()
    step.advance(4)
    path = tmp_path/"release.npz"
    step.save(path, path_identity="paired")
    resumed = _press()
    resumed.load(path, path_identity="paired")
    for s in (step, resumed):
        assert s.state.contacts["top"]["separation_release"] == 0.
        s.advance(1)
        r = s.state.contacts["top"]
        assert r["spring_energy"] == 0.
        assert r["separation_release"] == pytest.approx(.5*1.**2/(500.*2))
        assert r["friction_dissipation"] == pytest.approx(.008)
        assert s.state.contacts["bottom"]["separation_release"] == 0.
        s.advance(1)
        r = s.state.contacts["top"]
        assert r["separation_release"] == pytest.approx(.0005)
        np.testing.assert_allclose(r["force"], [0., 0., -10.], atol=1.e-12)


def test_stick_force_rotates_without_artificial_shortening(tmp_path):
    # The wedge ridge lies along y; only the two x=1 nodes touch it.
    # Its translation turns their common contact normal through 20 degrees.
    a = np.deg2rad(20.)
    c, h = np.cos(a), np.sin(a)
    z0 = np.sqrt((THICKNESS/2)**2 - .002**2)
    xyz = np.array([[u, y, abs(u)] for u in (-.3, 0., .3) for y in (-2., 2.)])
    xyz += [1.-.002, 0., z0]
    tri = [[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]]
    path = [[0., 0., 0.], [.002, 0., .020-z0], [.002-.020*h, 0., .020*c-z0]]
    s = _fixed_tool(xyz, tri, path, mu=1.)
    s.advance(1)
    np.testing.assert_allclose(s.state.contacts["top"]["force"], [1., 0., -5.], atol=1.e-12)
    s.save(tmp_path/"stick.npz", path_identity="ridge")
    resumed = _fixed_tool(xyz, tri, path, mu=1.)
    resumed.load(tmp_path/"stick.npz", path_identity="ridge")
    for step in (s, resumed):
        step.advance(1)
        r = step.state.contacts["top"]
        # The existing spring keeps magnitude 1 before the new slip.
        shear = -1. + 500.*.020*h
        expected = 5.*np.array([h, 0., -c]) - shear*np.array([c, 0., h])
        np.testing.assert_allclose(r["force"], expected, atol=1.e-12, rtol=0.)
        assert r["friction_dissipation"] == 0.
        assert r["spring_energy"] == pytest.approx(.5*5.*.005 + shear**2/1000.)


def test_limit_uses_the_opposite_side_not_just_edge_length():
    from agentfem.mechanics.director_shell import _contact_gauge
    x = np.array([[0., 0., 0.], [2., 0., 0.], [2.5, .1, 0.], [.5, .1, 0.]])
    q = np.array([[0, 1, 2, 3]])
    np.testing.assert_allclose(_contact_gauge(x, q, .3, "facet"), .1)
    np.testing.assert_allclose(_contact_gauge(x, q, .3, None), .3)
    np.testing.assert_allclose(_contact_gauge(x, q, .03, "facet"), .03)


def test_force_clock_and_offset_moment_after_certified_free_travel(tmp_path):
    # Flat tool starts outside the narrow band.  Close without slip, then
    # pull in the 3:4 direction to the Coulomb limit.  The lever arm is t/2.
    x = RECT*5
    x[:, 2] = .095
    path = [[0., 0., dz] for dz in (0., -.02, -.04, -.06, -.07, -.08)]
    path.append([.006, .008, -.08])
    def fixture():
        return _fixed_tool(x, [[2, 1, 0], [3, 2, 0]], path, mu=.25)
    a = fixture()
    a.advance(2)
    assert a.summary()["stationary_intervals"] == 2
    cp = a.save(tmp_path/"approach.npz", path_identity="approach")
    b = fixture()
    b.load(cp, path_identity="approach")
    for plan in (a, b):
        plan.advance(4)
        r = plan.state.contacts["top"]
        np.testing.assert_allclose(r["force"], [3., 4., -20.], atol=1.e-12)
        np.testing.assert_allclose(r["moment"], [-.1, .075, 0.], atol=1.e-12)
        assert plan.summary()["stationary_intervals"] == 2
        assert plan.state.energy["external_work"] == 0.


def test_cylindrical_tool_refines_toward_analytic_force_and_moment():
    # Offset cylinder over four stationary nodes. There is no Hertz or
    # continuum pressure assumption: compare the same nodal penalty law.
    radius, cx, start, drop = 100., .37, .028, .014
    delta = RECT - [cx, 0., radius + start - drop]
    delta[:, 1] = 0.
    distance = np.linalg.norm(delta, axis=1)
    f = 500.*(THICKNESS/2 - (distance-radius))[:, None]*delta/distance[:, None]
    expected = np.r_[f.sum(axis=0), np.cross(RECT, f).sum(axis=0)]
    errors = []
    for n in (8, 32, 128, 512):
        x = np.repeat(np.linspace(-1.9, 2.1, n+1), 2)
        z = start + radius - np.sqrt(radius**2 - (x-cx)**2)
        xyz = np.column_stack((x, np.tile([-2., 2.], n+1), z))
        tri = [(i, i+1, i+2) for i in range(0, 2*n, 2)]
        tri += [(i+2, i+1, i+3) for i in range(0, 2*n, 2)]
        plan = _fixed_tool(xyz, tri, [[0., 0., 0.], [0., 0., -drop]], mu=0.)
        plan.advance(1)
        r = plan.state.contacts["top"]
        assert r["active"] == 4
        errors.append(np.linalg.norm(np.r_[r["force"], r["moment"]]-expected))
    assert errors[-1] < .002 and errors[-1] < errors[0]/100, errors


def test_signed_penetration_cannot_exit_the_search_band_behind_the_tool():
    xyz = RECT*5
    xyz[:, 2] = THICKNESS/2
    path = [[0., 0., -i*.07] for i in range(3)]
    s = _fixed_tool(xyz, [[2, 1, 0], [3, 2, 0]], path, penetration_limit=.08)
    s.advance(1)
    first = s.state.contacts["top"]
    assert first["active"] == 4
    with pytest.raises(RuntimeError, match="penetration"):
        s.advance(1)
    assert s.increment == 1
    np.testing.assert_array_equal(s.state.contacts["top"]["force"], first["force"])


def test_coplanar_triangle_fan_near_vertex_does_not_depend_on_face_order():
    # Squared distances to both incident edges round to the interior value.
    xyz = np.array([[x, y, THICKNESS/2] for x, y in
                    [(1., .5), (1.5, .5), (1., 1.), (.5, .5), (1., 0.)]])
    tri = [[0, 1, 4], [0, 3, 2], [0, 4, 3], [0, 2, 1]]
    for order in (tri, tri[::-1]):
        s = _fixed_tool(xyz, order, [[0., 0., 0.], [-1.e-11, -1.e-11, -.005]])
        s.advance(1)
        r = s.state.contacts["top"]
        assert r["active"] == 1
        assert r["force"][2] == pytest.approx(-2.5)


def test_dashpot_work_starts_only_when_the_tool_reaches_the_blank():
    xyz = RECT*5
    xyz[:, 2] = THICKNESS/2 + .004
    s = _fixed_tool(xyz, [[2, 1, 0], [3, 2, 0]],
                    [[0., 0., 0.], [0., 0., -.005]], contact_damping=.1)
    s.advance(1)
    r = s.state.contacts["top"]
    # Four equal tributary areas of .5, active closure of .001.
    dashpot = .1*np.sqrt(500.*s.mass[:, 0]).sum()*.005/DT
    assert r["damping_dissipation"] == pytest.approx(dashpot*.001)
