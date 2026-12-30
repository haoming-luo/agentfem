# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Sparse backend invariants independent of the compiled form catalogue."""

from types import SimpleNamespace

from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest
from scipy.sparse import csr_matrix
import ufl

from agentfem.backends._modal import _serial_modes


def _pencil(*, target_frequency=None, skew=False):
    # A P1 axial rod with one constrained end, using a chain independent
    # of DOLFINx cell numbering. Deliberately mix exceptionally different
    # coordinate scales while preserving the generalized eigenvalues.
    n = 24
    domain = mesh.create_unit_interval(MPI.COMM_SELF, n)
    space = fem.functionspace(domain, ("Lagrange", 1))
    u = fem.Function(space)
    constraints = [SimpleNamespace(dof_indices=lambda: (np.array([0]), 1))]
    shape = ufl.TrialFunction(space) * ufl.TestFunction(space) * ufl.dx
    scales = np.tile([1.0e-3, 1.0], n // 2 + 1)[: n + 1]

    def operator(matrix):
        sparse = csr_matrix(scales[:, None] * matrix * scales[None])
        return SimpleNamespace(expression=shape, assemble_matrix=lambda **kw: sparse)

    off = np.diag(np.ones(n), 1) + np.diag(np.ones(n), -1)
    count = np.diag(off.sum(axis=1))
    stiffness = n * (count - off)
    if skew:
        stiffness[1, 2] *= 0.5
    mass = (2 * count + off) / (6 * n)
    return n, _serial_modes(
        u, operator(stiffness), operator(mass), 3, constraints, target_frequency, 1.0e-11, 500
    )


@pytest.mark.parametrize("shift", [None, 3.0])
def test_sparse_rod_against_consistent_mass_spectrum(shift):
    n, result = _pencil(target_frequency=shift)
    angle = np.pi * (np.arange(n) + 0.5) / n
    reference = 6 * n * n * (1 - np.cos(angle)) / (2 + np.cos(angle))
    target = (2 * np.pi * (shift or 0)) ** 2
    nearest = np.argsort(abs(reference - target))[:3]
    selected = sorted(result.candidates, key=lambda c: abs(c.eigenvalue - target))[:3]
    np.testing.assert_allclose([c.eigenvalue for c in selected], reference[nearest], rtol=1.0e-10)
    assert max(c.residual_norm for c in selected) < 1.0e-8
    assert all(c.mode_shape.x.array[0] == 0.0 for c in selected)
    assert result.free_dofs == n and result.constrained_dofs == 1
    np.testing.assert_allclose(result.mass_gram, np.eye(len(result.candidates)), atol=1.0e-11)


def test_sparse_pencil_rejects_unsymmetric_stiffness():
    with pytest.raises(ValueError, match="symmetric"):
        _pencil(skew=True)
