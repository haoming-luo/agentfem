# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent controls for rate integration and P1 force assembly."""

import numpy as np
import pytest

from agentfem import constitutive, elements


def law(shear="schur", nu=0.3):
    m = constitutive.isotropic_elastic(young=350.0, density=2.0, poisson=nu)
    return constitutive.JaumannPlaneStress(m, shear=shear)


@pytest.fixture(params=("numpy", "native"))
def backend(request):
    if request.param == "native":
        pytest.importorskip("agentfem._plane_triangle")
    return request.param


def test_point_analytical_diagonal_and_plane_stress_limits():
    a = 1.03
    for nu in (-0.2, 0.3, 0.499999999):
        mat = law(nu=nu)
        k = 350.0 / (1 - nu**2)
        inc = (a - 1) / a
        expected = [k * inc / a**2, nu * k * inc, 0.0, -nu / (1 - nu) * inc]
        np.testing.assert_allclose(mat.update(np.eye(2), np.diag([a, 1.0])), expected)
        assert mat.summary()["shear"] == "schur"
    with pytest.raises(ValueError):
        law("some_other_law")
    with pytest.raises(ValueError):
        mat.update(np.eye(2), np.eye(3))
    with pytest.raises(FloatingPointError):
        mat.update(np.eye(2), np.eye(2), [0.0, 0.0, 0.0, -0.5])


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def test_frame_covariance_and_rotation_refinement():
    mat = law()
    old = np.array([[1.0, 0.11], [0.0, 0.9]])
    new = np.array([[1.01, 0.04], [-0.02, 0.94]])
    hist = np.array([3.0, 4.0, 2.0, 0.02])
    R = rotation(0.81)
    np.testing.assert_allclose(
        mat.update(R @ old, R @ new, hist), mat.update(old, new, hist), atol=1.0e-12
    )

    def residual(n):
        state = None
        for j in range(n):
            state = mat.update(rotation(j / n), rotation((j + 1) / n), state)
        return np.linalg.norm(state[:3])

    # Endpoint integration creates a first-order stress error under finite spin.
    # It must vanish under refinement, not be misreported as exact objectivity.
    assert 0 < residual(64) < 0.52 * residual(32)


def test_uniaxial_patch_permuted_dofs_and_balanced_reactions(backend):
    # 2 x 1, opposite triangle orientations. F=diag(a,1) at all points.
    X = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    a = 1.04
    blocks = np.array([2, 0, 3, 1])
    u = np.zeros_like(X)
    u[blocks, 0] = (a - 1) * X[:, 0]
    k = 350.0 / (1 - 0.3**2)
    p = k * (a - 1) / a**2
    q = 0.3 * k * (a - 1) / a
    for h in (0.7, 1.4):
        op = elements.PlaneStressTriangle(
            X,
            [[0, 1, 2], [0, 3, 2]],
            law(),
            block_dofs=blocks,
            thickness=h,
            backend=backend,
        )
        assert op.summary()["backend"] == backend
        force = op.internal(np.zeros(8), u.ravel()).reshape(-1, 2)[blocks]
        expected = h * np.array([[-p / 2, -q], [p / 2, -q], [p / 2, q], [-p / 2, q]])
        np.testing.assert_allclose(force, expected)
        np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-13)
        np.testing.assert_allclose(op.state, 0.0)
        op.commit()
        np.testing.assert_allclose(op.first_piola(u.ravel()), [np.diag([p, q])] * 2)
        np.testing.assert_allclose(op.gradients.sum(axis=1), 0.0)
        with pytest.raises(RuntimeError):
            op.commit()


def test_pending_state_invalidated_on_rejection_and_failed_retry(backend):
    op = elements.PlaneStressTriangle(
        [[0, 0], [1, 0], [0, 1]], [[0, 1, 2]], law(), backend=backend
    )
    z = np.zeros(6)
    u = np.array([0, 0, 0.01, 0.02, -0.04, 0.01])
    f = op.internal(z, u).copy()
    op.rollback()
    op.rollback()
    with pytest.raises(RuntimeError):
        op.commit()
    np.testing.assert_array_equal(op.internal(z, u), f)
    # New attempted step reverses element orientation. The previous valid
    # trial must not survive as a stale committable state.
    with pytest.raises(FloatingPointError):
        op.internal(z, [0, 0, -2, 0, 0, 0])
    with pytest.raises(RuntimeError):
        op.commit()
    np.testing.assert_array_equal(op.state, 0.0)
    np.testing.assert_array_equal(op.internal(z, u), f)
    op.commit()
    previous = op.state
    assert not previous.flags.writeable
    np.testing.assert_allclose(op.internal(u, u), f)
    op.commit()
    np.testing.assert_array_equal(op.state, previous)
    with pytest.raises(ValueError):
        op.internal(z, np.full(6, np.nan))


@pytest.mark.parametrize("shear", ("schur", "legacy_mixed"))
def test_multiaxial_rotating_nonuniform_path_matches_point_law(backend, shear):
    X = np.array([[0.1, 0.2], [1.3, 0.3], [0.4, 1.6], [1.2, 1.3]])
    op = elements.PlaneStressTriangle(
        X, [[0, 1, 2], [3, 2, 1]], law(shear), backend=backend
    )
    old = np.zeros(X.size)
    state = None
    rng = np.random.default_rng(17)
    for j in range(1, 9):
        new = ((X @ rotation(j / 10).T - X) + rng.normal(size=X.shape) * 0.015).ravel()
        F = op.deformation_gradient(new)
        state = law(shear).update(op.deformation_gradient(old), F, state)
        force = op.internal(old, new).reshape(-1, 2)
        np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1.0e-12)
        moment = (X + new.reshape(-1, 2)).T @ force
        np.testing.assert_allclose(moment, moment.T, atol=1.0e-12)
        op.commit()
        np.testing.assert_allclose(op.state, state, atol=1.0e-11)
        old = new


def test_legacy_shear_is_opt_in_and_has_no_effect_on_other_entries():
    F = np.array([[1.0, 0.12], [0.05, 1.0]])
    a = law().update(np.eye(2), F)
    b = law("legacy_mixed").update(np.eye(2), F)
    assert abs(a[2] - b[2]) > 0.01
    np.testing.assert_array_equal(a[[0, 1, 3]], b[[0, 1, 3]])


def test_bad_triangle_or_mapping():
    X = [[0, 0], [1, 0], [0, 1]]
    for cells in ([[0, 1, 1]], [[0, 1, -1]], [[0, 1, 3]], [[0.0, 1.0, 2.0]]):
        with pytest.raises(ValueError):
            elements.PlaneStressTriangle(X, cells, law())
    for opts in ({"block_dofs": [0, 1, 1]}, {"thickness": -1}, {"backend": "disabled"}):
        with pytest.raises(ValueError):
            elements.PlaneStressTriangle(X, [[0, 1, 2]], law(), **opts)


def test_independent_stress_provider_and_trial_rejection():
    class Fiber:
        state_width = 3

        def summary(self):
            return {"name": "axial fiber"}

        def update(self, old, new, state):
            assert not state.flags.writeable
            trial = state.copy()
            trial[:, 0] = new[:, 0, 0] ** 2 - 1
            return trial

    args = ([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]], Fiber())
    with pytest.raises(ValueError, match="fused"):
        elements.PlaneStressTriangle(*args, backend="native")
    element = elements.PlaneStressTriangle(*args)
    zero = np.zeros(6)
    stretch = np.array([0., 0., .2, 0., 0., 0.])
    expected = .5 * 1.2 * (1.2**2 - 1)
    np.testing.assert_allclose(element.internal(zero, stretch), [-expected, 0, expected, 0, 0, 0])
    element.rollback()
    np.testing.assert_array_equal(element.state, np.zeros((1, 3)))
    element.internal(zero, stretch)
    element.commit()
    np.testing.assert_allclose(element.state, [[.44, 0, 0]])
