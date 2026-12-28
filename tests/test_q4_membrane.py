# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent controls for non-affine Q4 membrane response and contact geometry."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from test_reduced_director_shell import (
    E, RECT, SKEW, THICKNESS, _linearization, _require_native_q4, _shell,  # noqa: F401
)
from agentfem.mechanics.director_shell import _contact_gauge

pytestmark = pytest.mark.usefixtures("_require_native_q4")


def _enhanced(x):
    return _shell(x, membrane_stabilization="enhanced")


@pytest.mark.parametrize("length,height", [(1., 1.), (4., 1.), (1., 4.)])
def test_in_plane_bending_energy_and_moment(length, height):
    x = RECT * [length/2, height, 1.]
    u = np.zeros((4, 6))
    k = 1.e-4
    # Exact plane stress solution: sigma_x = -E*k*y, tau_xy = sigma_y = 0.
    u[:, 0] = -k*x[:, 0]*x[:, 1]
    u[:, 1] = .5*k*(x[:, 0]**2+.25*x[:, 1]**2)
    m = E*k*THICKNESS*height**3/12.
    p = _enhanced(x).probe(u)
    assert p["hourglass_energy"] == pytest.approx(.5*m*k*length, rel=1.e-9, abs=1.e-18)
    assert -x[1:3, 1] @ p["internal"][1:3, 0] == pytest.approx(m, rel=1.e-9)
    assert abs(_shell(x).probe(u)["hourglass_energy"]/p["hourglass_energy"]-1.) > .01


def test_stiffness_floor_and_stable_step_are_explicit():
    x = RECT*[5., 1., 1.]
    shell = _enhanced(x)
    assert shell.summary()["membrane_floor_clipped_cells"] == 1
    basis = np.zeros((20, 4, 6))
    basis[:, :, :5] = np.eye(20).reshape(20, 4, 5)
    k = _linearization(shell, basis)
    m = np.sqrt(shell.mass[:, [0, 0, 0, 1, 1]]).ravel()
    ev = np.linalg.eigvalsh(k/np.outer(m, m))
    assert np.count_nonzero(ev > ev[-1]*1.e-9) == 14
    assert ev[-1]*shell.summary()["initial_dt_estimate"]**2 <= 4.
    with pytest.raises(ValueError, match="membrane_stabilization"):
        _shell(membrane_stabilization="unknown")


@pytest.mark.parametrize("amplitude", [.01, .24])
def test_contact_free_mode_correction_is_a_potential_in_any_frame(amplitude):
    # Subtract the original residual: isolate energy and forces of the
    # correction alone under finite, non-isotropic shear and nonzero warp.
    def difference(x, u):
        p, b = _enhanced(x).probe(u), _shell(x).probe(u)
        return p["hourglass_energy"]-b["hourglass_energy"], p["internal"]-b["internal"]

    rng = np.random.default_rng(712)
    u = np.zeros((4, 6))
    u[:, :3] = SKEW @ np.array([[.3, .17, .2], [.08, -.16, .04], [0., 0., 0.]])
    u[:, :3] += np.outer([1., -1., 1., -1.], [amplitude, -.23*amplitude, .06])
    value, f = difference(SKEW, u)
    q = Rotation.from_rotvec([0., 0., .81]).as_matrix()
    rotated, g = difference(SKEW@q.T, (u.reshape(-1, 3) @ q.T).reshape(4, 6))
    np.testing.assert_allclose(value, rotated, rtol=2.e-11)
    np.testing.assert_allclose(f[:, :3]@q.T, g[:, :3], atol=1.e-12)
    np.testing.assert_allclose(np.cross(SKEW+u[:, :3], f[:, :3]).sum(axis=0), 0., atol=1.e-12)
    v = rng.normal(size=u.shape)
    v[:, 3:] = 0.
    eps = 1.e-6
    grad = (difference(SKEW, u+eps*v)[0]-difference(SKEW, u-eps*v)[0])/(2*eps)
    np.testing.assert_allclose(grad, np.sum(v*f), rtol=1.e-7, atol=2.e-10)


def test_dual_contact_gauge_uses_both_halves_of_the_shared_node_ring():
    x = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                  [1.2, 0., 0.], [1.2, 1., 0.]])
    cells = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    expected = [.3, .1, .1, .3, .1, .1]
    for q in (cells, np.roll(cells[::-1], 1, axis=1)):
        np.testing.assert_allclose(_contact_gauge(x, q, .3, "dual"), expected)
        np.testing.assert_allclose(_contact_gauge(x, q, .08, "dual"), .08)
        np.testing.assert_allclose(_contact_gauge(x, q, .3, "facet"), [.3, .2, .2, .3, .2, .2])


def test_stabilization_is_bounded_but_keeps_a_positive_tangent():
    # A square under a checkerboard displacement has an unchanged centre
    # and directors. The unmodified base energy remains exactly k0*h^2/2.
    from test_reduced_director_shell import HARDENING, YIELD
    x = RECT*[.5, 1., 1.]
    enhanced, old = _enhanced(x), _shell(x)
    cap = 2*(1.-.25)*(YIELD+HARDENING)**2*THICKNESS/E
    k0 = .05*E/2.5*THICKNESS*2/4
    delta = E*THICKNESS/12.-k0
    start = np.sqrt(cap/delta)
    for h in (.5*start, 1.5*start):
        u = np.zeros((4, 6))
        u[:, 0] = h/4*np.array([1., -1., 1., -1.])
        p = enhanced.probe(u)
        base = old.probe(u)
        f = p["internal"][0, 0] - base["internal"][0, 0]
        assert f == pytest.approx(delta*min(h, start))
        assert base["internal"][0, 0] == pytest.approx(k0*h)
        assert p["hourglass_energy"] == pytest.approx(.5*k0*h*h+f*(h-.5*min(h, start)))
        np.testing.assert_allclose(p["layers"], 0., atol=1.e-12)


def test_enhanced_checkpoint_cannot_resume_as_uniform(tmp_path):
    shell = _enhanced(SKEW)
    shell.advance(3)
    path = shell.save(tmp_path/"modes.npz", path_identity="plate")
    with pytest.raises(ValueError, match="trajectory"):
        _shell(SKEW).load(path, path_identity="plate")
    other = _enhanced(SKEW)
    other.load(path, path_identity="plate")
    assert other.increment == 3
    np.testing.assert_array_equal(other.state.u, shell.state.u)


def test_dual_limits_contact_radius_not_section_mass_or_bending():
    from test_q4_contact_history import _fixed_tool
    # 0.08-wide patch, t=0.05: the dual caps the diameter at 0.04.
    x = RECT*[.04, .08, 1.]
    tool = RECT.copy()
    tool[:, 2] = .025
    path = [[0., 0., 0.], [0., 0., -.004], [0., 0., -.006]]
    def fixture(mode):
        return _fixed_tool(tool, [[2, 1, 0], [3, 2, 0]], path, mu=0.,
                           x=x, contact_thickness_limit=mode)
    new, old = fixture("dual"), fixture("facet")
    np.testing.assert_array_equal(new.mass, old.mass)
    assert new.summary()["thickness"] == THICKNESS
    assert new.summary()["minimum_contact_thickness"] == pytest.approx(.04)
    for shell in (new, old):
        shell.advance(1)
    assert new.state.contacts["top"]["active"] == 0
    assert old.state.contacts["top"]["active"] == 4
    new.advance(1)
    assert new.state.contacts["top"]["force"][2] == pytest.approx(-1000.*.08**2*.001)
