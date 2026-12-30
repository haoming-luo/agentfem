# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Scale and accuracy contracts for the serial modal search, independent of assembly."""

from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import _modal_search, dynamics


def _search(monkeypatch, K, M):
    # Retain the real search, mass normalization and post-checks.
    dofs = SimpleNamespace(index_map=SimpleNamespace(size_local=len(K)), index_map_bs=1)
    space = SimpleNamespace(dofmap=dofs)
    monkeypatch.setattr(_modal_search, "_dense_step", lambda *_: (space, np.arange(len(K)), K, M))
    return dynamics.search_modes(
        SimpleNamespace(modes=2), method="interval", frequencies_hz=(0., 1.)
    )


@pytest.mark.parametrize("scale", [1.e-10, 1., 1.e11])
@pytest.mark.parametrize("operator", ["stiffness", "mass"])
def test_common_scale_preserves_frequencies_and_skew_rejection(monkeypatch, scale, operator):
    K, M = scale*np.diag([1., 2.]), scale*np.eye(2)
    A = K if operator == "stiffness" else M
    A[0, 1] = np.finfo(float).eps*scale  # cancellation near a nominal zero
    basis = _search(monkeypatch, K, M)
    np.testing.assert_allclose(basis.eigenvalues, [1., 2.], rtol=1.e-13)
    assert np.max(basis.residual_norms) < 1.e-13

    A[0, 1] = .8*scale
    with pytest.raises(ValueError, match="symmetric"):
        _search(monkeypatch, K, M)


@pytest.mark.parametrize("wrong", [2.01, np.nan])
def test_orthonormal_vectors_do_not_certify_an_eigenpair(monkeypatch, wrong):
    # A successful driver status and exact mass orthogonality can hide a bad pole.
    import scipy.linalg

    monkeypatch.setattr(scipy.linalg, "eigh",
                        lambda *a, **kw: (np.array([1., wrong]), np.eye(2)))
    with pytest.raises(ValueError, match="mode 2.*residual"):
        _search(monkeypatch, np.diag([1., 2.]), np.eye(2))


def test_interval_refines_low_pole_but_never_accepts_wrong_vector_or_band(monkeypatch):
    import scipy.linalg

    vectors = np.eye(3)[:, :2]
    poles = np.array([1.000001, 2.])
    monkeypatch.setattr(scipy.linalg, "eigh", lambda *a, **kw: (poles.copy(), vectors.copy()))
    K = np.diag([1., 2., 1.e12])
    basis = _search(monkeypatch, K, np.eye(3))
    np.testing.assert_array_equal(basis.eigenvalues, [1., 2.])
    assert basis.metadata["before_rayleigh_refinement"]["1"]["residual"] > 1.e-7
    assert np.max(basis.residual_norms) == 0

    vectors[2, 0] = 1.e-15
    with pytest.raises(ValueError, match="residual"):
        _search(monkeypatch, K, np.eye(3))
    vectors[2, 0] = 0
    K[0, 0], poles[0] = -1.e-6, 1.e-6
    with pytest.raises(ValueError, match="residual"):
        _search(monkeypatch, K, np.eye(3))


def test_band_selection_checks_omitted_modes_and_reports_corrected_poles(monkeypatch):
    import scipy.linalg

    space = SimpleNamespace(dofmap=SimpleNamespace(index_map=SimpleNamespace(size_local=3), index_map_bs=1))
    K = np.diag([1., 2., 1.e12])
    monkeypatch.setattr(_modal_search, "_dense_step", lambda *_: (space, np.arange(3), K, np.eye(3)))
    poles = np.array([1.000001, 2.])
    monkeypatch.setattr(scipy.linalg, "eigh", lambda *a, **kw: (poles.copy(), np.eye(3)[:, :2]))
    opts = dict(method="interval", frequencies_hz=(0., 1.), interval_selection="highest")
    basis = dynamics.search_modes(SimpleNamespace(modes=1), **opts)
    np.testing.assert_allclose(basis.metadata["omitted_hz"], [1/(2*np.pi)], rtol=1.e-13)
    np.testing.assert_array_equal(basis.eigenvalues, [2.])
    poles[0] = 1.1
    with pytest.raises(ValueError, match="residual"):
        dynamics.search_modes(SimpleNamespace(modes=1), **opts)


@pytest.mark.parametrize("selection,positions", [("lowest", [0, 1]), ("highest", [2, 3])])
def test_band_reports_truncated_doublet_without_adding_or_moving_modes(monkeypatch, selection, positions):
    space = SimpleNamespace(dofmap=SimpleNamespace(index_map=SimpleNamespace(size_local=4), index_map_bs=1))
    K = np.diag([1., 2., 2., 4.])
    monkeypatch.setattr(_modal_search, "_dense_step", lambda *_: (space, np.arange(4), K, np.eye(4)))
    options = dict(method="interval", frequencies_hz=(0., 1.), interval_selection=selection)
    cut = dynamics.search_modes(SimpleNamespace(modes=2), **options)
    np.testing.assert_allclose(cut.eigenvalues, K.diagonal()[positions], rtol=1.e-13)
    info = cut.to_result().metadata["modal_basis"]
    assert info["selected_positions"] == positions
    assert info["selected_clusters_complete"] is False
    whole = dynamics.search_modes(SimpleNamespace(modes=3), **options)
    assert whole.metadata["selected_clusters_complete"] is True


def test_dense_modes_verify_reciprocal_pencil_against_original_equations(monkeypatch):
    K, M = np.diag([2., 12., 1.e12]), np.diag([2., 3., 1.])
    solve = dynamics._dense_eigh

    def inaccurate_low_mode(a, b):
        values, vectors = solve(a, b)
        if a is K:
            values[0] += 1.e-6
        return values, vectors

    monkeypatch.setattr(dynamics, "_dense_eigh", inaccurate_low_mode)
    basis = dynamics.solve_dense_modes(K, M, modes=2)
    assert basis.metadata["reciprocal_pencil"]
    np.testing.assert_allclose(basis.eigenvalues, [1., 4.])
    np.testing.assert_allclose(basis.modes.T @ M @ basis.modes, np.eye(2), atol=1.e-14)
    assert np.max(basis.residual_norms) < 1.e-14

    def broken(a, b):
        values, vectors = inaccurate_low_mode(a, b)
        if a is M:
            vectors[0, -1] *= 2
        return values, vectors

    monkeypatch.setattr(dynamics, "_dense_eigh", broken)
    with pytest.raises(ValueError, match="orthonormal"):
        dynamics.solve_dense_modes(K, M, modes=2)


def test_dense_modal_scale_does_not_define_rigid_modes_or_mask_skew():
    wide = dynamics.solve_dense_modes(np.diag([1., 2.e12]), np.eye(2), modes=1)
    np.testing.assert_array_equal(wide.eigenvalues, [1.])
    K = np.diag([1., 2.]) * 1.e-20
    basis = dynamics.solve_dense_modes(K, np.eye(2))
    np.testing.assert_allclose(basis.eigenvalues, [1.e-20, 2.e-20], rtol=1.e-13, atol=0.)
    K[0, 1] = .8e-20
    with pytest.raises(ValueError, match="symmetric"):
        dynamics.solve_dense_modes(K, np.eye(2))
    for bad in (K * 1j, np.diag([1., np.nan])):
        with pytest.raises(ValueError):
            dynamics.solve_dense_modes(bad, np.eye(2))
