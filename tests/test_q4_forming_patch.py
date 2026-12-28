# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A unit-area skew blank between two triangulated saddles."""
import numpy as np
import pytest

from agentfem import amplitudes as amp, boundary_models as bm, constitutive, interactions
from agentfem.mechanics.director_shell import DirectorShell
from test_reduced_director_shell import DT, E, RHO, THICKNESS, _require_native_q4  # noqa: F401

pytestmark = pytest.mark.usefixtures("_require_native_q4")
BLANK = np.array([[-.8, -.4, 0.], [.6, -.2, 0.], [.2, .6, 0.], [-.4, .8, 0.]])


def _reference_areas():
    # Integrate the four bilinear shape functions over the skew blank
    # independently by 2x2 Gauss quadrature on the unit square.
    w = np.zeros(4)
    points = .5 + np.array([-1., 1.])/np.sqrt(12.)
    for s in points:
        for t in points:
            ds = np.array([t-1., 1.-t, t, -t]) @ BLANK
            dt = np.array([s-1., -s, s, 1.-s]) @ BLANK
            w += .25*np.cross(ds, dt)[2]*np.array([(1-s)*(1-t), s*(1-t), s*t, (1-s)*t])
    return w


def _press(mu, dt, *, fixed=None):
    # Sample z = +/- .035 + .01 (x² - y²) on a 3x3 grid. The facets
    # interpolate .01 (|x| - |y|), with a different slope in each quadrant.
    grid = (-1., 0., 1.)
    tri = np.array([face for i in (0, 1, 3, 4)
                    for face in ((i, i+1, i+4), (i, i+4, i+3))])
    law = interactions.ContactProperty(normal=bm.frictionless_penalty_contact_law(1000.),
                                       friction=bm.penalty_coulomb_friction_law(mu, 500.))
    # Close, draw the upper tool along x, hold both still, then retract.
    t = DT*np.array([0, 10, 15, 18, 28])
    draw = amp.tabular(t, [0., 0., .004, .004, .004])
    zero = amp.constant(0.)
    tools = []
    for sign, side in ((1, "top"), (-1, "bottom")):
        xyz = np.array([(x, y, sign*.035 + .01*(x*x-y*y)) for y in grid for x in grid])
        surface = bm.triangulated_rigid_surface(vertices=xyz, name=side,
                                                triangles=tri[:, ::-1] if sign > 0 else tri)
        dz = amp.tabular(t, sign*np.array([0., -.010, -.010, -.010, 0.]))
        tools.append(law.shell_surface(surface, side=side, name=side, rim="leave",
                                       translation=(draw if sign > 0 else zero, zero, dz)))
    material = constitutive.Hill48Plasticity(young=E, poisson=.25, ratios=(1.,)*6,
                                            plastic_strain=(0., 1.), yield_stress=(20., 120.))
    return DirectorShell(coordinates=BLANK, cells=[[0, 1, 2, 3]], material=material,
                         density=RHO, thickness=THICKNESS, dt=dt, hourglass=.05,
                         fixed=fixed, tools=tools)


def test_saddle_normals_contact_opposite_edges_of_fixed_blank():
    shell = _press(0., DT, fixed=np.ones((4, 6), bool))
    shell.advance(10)
    # The two near corners per tool have vertical clearance .021, the
    # others .029. Divide by the plane-normal length for signed distance.
    length = np.sqrt(1. + 2*.01**2)
    depth = THICKNESS/2 - .021/length
    for side, nodes, nz in (("top", [2, 3], -1.), ("bottom", [0, 1], 1.)):
        r = shell.state.contacts[side]
        assert r["active"] == 2
        assert r["penetration"] == pytest.approx(depth)
        normals = np.array([[.01, -.01, nz], [-.01, -.01, nz]])/length
        forces = 1000.*_reference_areas()[nodes, None]*depth*normals
        np.testing.assert_allclose(r["force"], forces.sum(axis=0), atol=1.e-12)
        np.testing.assert_allclose(r["moment"], np.cross(BLANK[nodes], forces).sum(axis=0),
                                   atol=1.e-12)


@pytest.mark.parametrize("mu", [0., .2])
def test_free_blank_draw_hold_and_release(mu):
    depths = []
    for refine in (1, 2):
        shell = _press(mu, DT/refine)
        shell.advance(15*refine)
        stop = shell.state.contacts["top"]["position"]
        shell.advance(3*refine)
        held = shell.state.contacts["top"]
        np.testing.assert_allclose(held["position"], stop, atol=1.e-14)
        assert held["active"] == 2
        if mu:
            assert held["force"][0] > .3
            assert held["friction_dissipation"] > 0.
        else:
            # Even without friction the two sloping facets exert a net
            # horizontal force, because the supported areas differ.
            x, y, z = (BLANK+shell.state.u[:, :3]-stop).T
            n = np.column_stack((.01*np.sign(x), -.01*np.sign(y), -np.ones(4)))
            length = np.sqrt(1.+2*.01**2)
            gap = (.035+.01*(abs(x)-abs(y))-z)/length
            normal_load = 1000.*_reference_areas()*np.maximum(0., THICKNESS/2-gap)
            np.testing.assert_allclose(held["force"], normal_load @ n/length, atol=1.e-12, rtol=0.)
            assert held["friction_dissipation"] == 0.
        shell.advance(10*refine)
        end = shell.state
        for r in end.contacts.values():
            assert r["active"] == 0 and r["spring_energy"] == 0.
            np.testing.assert_array_equal(r["force"], 0.)
        # The lower edge rises and the upper edge falls. Only friction
        # transfers appreciable net momentum in the direction of the draw.
        depths.append(end.u[:, 2]*[1., 1., -1., -1.])
        assert np.all(depths[-1] > 1.e-5)
        vx = np.average(end.v[:, 0], weights=shell.mass[:, 0])
        assert vx > 2.e-5 if mu else abs(vx) < 1.e-6
    np.testing.assert_allclose(depths[0], depths[1], rtol=.002)
