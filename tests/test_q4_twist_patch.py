# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Warped Q4 checks independent of forming fixtures and fitted forces."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from test_reduced_director_shell import E, SKEW, THICKNESS, _shell


@pytest.fixture(autouse=True)
def _native():
    if not hasattr(pytest.importorskip("agentfem._hill_surface"), "_q4_create"):
        pytest.skip("requires native director-shell extension")


NU = .25
Q = Rotation.from_rotvec([.78, -.44, 1.16]).as_matrix()
Z = np.array([0., 0., 1.])


@pytest.mark.parametrize("curvature", [[[1., 0.], [0., 0.]], [[0., 1.], [1., 0.]],
                                       [[-.3, .45], [.45, .9]]])
def test_distorted_kirchhoff_patch_transmits_only_the_continuum_edge_moment(curvature):
    """Every chord integrates a linear slope exactly, including on a trapezoid."""
    shell = _shell(SKEW, nu=NU)
    k = np.array(curvature)
    x = (SKEW - SKEW.mean(axis=0))[:, :2]
    field = np.zeros((4, 6))
    field[:, 2] = .5*np.sum(x*(x @ k), axis=1)
    field[:, 3:5] = -x @ k

    def variation(eps):
        return (shell.probe(eps*field)["internal"] - shell.probe(-eps*field)["internal"])/(2*eps)

    # Only the infinitesimal patch is inextensional; remove O(eps²)
    # stretching terms before comparing moments on this very thin sheet.
    residual = (4*variation(1.e-4) - variation(2.e-4))/3
    D = E*THICKNESS**3/(12*(1-NU**2))
    moment = -D*((1-NU)*k + NU*np.trace(k)*np.eye(2))
    edge = np.roll(x, -1, axis=0) - x
    couples = np.column_stack((edge[:, 1], -edge[:, 0])) @ moment
    expected = .5*(couples + np.roll(couples, 1, axis=0))
    np.testing.assert_allclose(residual[:, 3:5], expected, rtol=1.e-8, atol=5.e-10)
    np.testing.assert_allclose(residual[:, :3], 0., atol=5.e-10)


def test_two_distorted_cells_have_only_six_free_modes_after_rigid_rotation():
    xyz = np.vstack((SKEW, [[2.8, -.3, 0.], [3.3, .44, 0.]]))
    shell = _shell(xyz, cells=((0, 1, 2, 3), (1, 4, 5, 2)))
    reference = np.zeros((6, 6))
    reference[:, :3] = xyz @ Q.T - xyz + [.11, -.42, .8]
    reference[:, 3:] = Q @ Z - Z
    directions = np.zeros((30, 6, 6))
    directions[:, :, :5] = np.eye(30).reshape(30, 6, 5)
    directions[:, :, 3:] = directions[:, :, 3:] @ Q.T

    def force(u):
        return shell.probe(u)["internal"]

    np.testing.assert_allclose(force(reference), 0., atol=2e-12)
    eps = 1.e-5
    rows = [(force(reference+eps*v) - force(reference-eps*v))/(2*eps) for v in directions]
    tangent = np.asarray(rows).reshape(30, -1) @ directions.reshape(30, -1).T
    np.testing.assert_allclose(tangent, tangent.T, atol=5.e-8, rtol=1.e-8)
    values = np.linalg.eigvalsh(.5*(tangent+tangent.T))
    cutoff = 1.e-8*values[-1]
    assert abs(values[:6]).max() < cutoff < values[6], values


def _edge_frame(x):
    edges = np.roll(x, -1, axis=0) - x
    return .5*(edges[:2] - edges[2:]).T


def _current(u):
    x = SKEW + u[:, :3]
    d = Z + u[:, 3:]
    return x, d / np.linalg.norm(d, axis=1)[:, None]


def _strain_measures(u):
    x, d = _current(u)
    ref = _edge_frame(SKEW)[:2]
    chords = _edge_frame(x)
    F = chords @ np.linalg.inv(ref)
    normal = np.cross(*F.T)
    J = np.linalg.norm(normal)
    first = F[:, 0] / np.linalg.norm(F[:, 0])
    basis = np.column_stack((first, np.cross(normal/J, first)))
    slope = _edge_frame(d) @ np.linalg.pinv(chords)
    curvature = basis.T @ slope @ basis
    # Fit the tangential shear vector to the two signed, opposite-edge
    # averages. Solve for it directly rather than using shape gradients.
    work = np.sum(.5*(d + np.roll(d, -1, axis=0))*(np.roll(x, -1, axis=0)-x), axis=1)
    shear = np.linalg.lstsq(chords.T, .5*(work[:2]-work[2:]), rcond=None)[0]
    return F, basis, J, curvature, shear @ shear


def test_warped_plastic_section_rotates_and_balances_instantaneous_virtual_work():
    shear_factor = .73
    shell = _shell(SKEW, shear_factor=shear_factor, nu=NU)
    x, y = SKEW[:, :2].T
    u = np.zeros((4, 6))
    u[:, 0], u[:, 1], u[:, 2] = .08*x+.04*y, -.02*y+.03*x*y, .15*x-.2*x*y
    u[:, 3], u[:, 4] = -.05*x+.18*y, .16*x+.08*y
    X, d = _current(u)
    u[:, 3:] = d - Z
    result = shell.probe(u)
    mean, dev, tau, peeq = result["layers"][0].T
    assert np.min(peeq) > 0
    rotated = shell.probe(np.column_stack((X @ Q.T - SKEW + [2., -.6, .33], d @ Q.T - Z)))
    np.testing.assert_allclose(rotated["layers"], result["layers"], atol=1.e-11)
    np.testing.assert_allclose(rotated["internal"].reshape(-1, 3),
                               result["internal"].reshape(-1, 3) @ Q.T, atol=2.e-11)

    # J2 work is not a potential. Hold stresses and current lever arms fixed
    # and contract with the virtual surface strain and change of curvature.
    # Only shear and stabilization energies are differentiated as potentials.
    F, frame, J, _, _ = _strain_measures(u)
    V = np.linalg.det(_edge_frame(SKEW)[:2])*THICKNESS
    z = np.linspace(-.5, .5, 7)*THICKNESS/J
    w = np.array([1., 4., 2., 4., 2., 4., 1.])/18
    stress = np.array([[mean+dev, tau], [tau, mean-dev]])
    N, M = stress @ w, stress @ (w*z)
    G = E/(2*(1+NU))

    def work(trial):
        gradient, _, _, curvature, shear2 = _strain_measures(trial)
        strain = frame.T @ (gradient-F) @ np.linalg.pinv(F) @ frame
        return (V*(np.sum(N*strain) + np.sum(M*curvature) + .5*shear_factor*G*shear2)
                + shell.probe(trial)["hourglass_energy"])

    # Only tangent director variations are admissible on the unit sphere.
    eps = 2.e-6
    for v in np.eye(24).reshape(24, 4, 6):
        v[:, 3:] -= d*np.sum(v[:, 3:]*d, axis=1)[:, None]
        expected = (work(u+eps*v) - work(u-eps*v))/(2*eps)
        assert np.sum(result["internal"]*v) == pytest.approx(expected, rel=1.e-7, abs=2.e-9)
