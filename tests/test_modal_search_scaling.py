# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Scale and accuracy contracts for the serial modal search, independent of assembly."""

from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import _modal_search, dynamics


def _search(monkeypatch, K, M):
    # Retain the real search, mass normalization and post-checks.
    dofs = SimpleNamespace(index_map=SimpleNamespace(size_local=2), index_map_bs=1)
    space = SimpleNamespace(dofmap=dofs)
    monkeypatch.setattr(_modal_search, "_dense_step", lambda *_: (space, np.arange(2), K, M))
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
