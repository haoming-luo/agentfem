# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small independent numerical controls for the serial structural backend."""

from types import SimpleNamespace

import dolfinx
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags, eye

from agentfem import operators
from agentfem.backends import _dual
from agentfem.backends._serial_stability import critical_modes
from agentfem.operators.discrete import DiscreteVectorSum
from agentfem.time.stability import linear_solid_stability


def solve(k, kg, free, modes=1):
    return critical_modes(k, kg, free, modes=modes, tolerance=1.e-10, maximum_iterations=300)[0]


def test_indefinite_stress_and_constrained_dof():
    # The most negative reciprocal is not a compressive critical mode.
    # Eliminate an artificial small positive factor on the support first.
    rng = np.random.default_rng(42)
    transform = np.eye(9) + rng.normal(scale=.05, size=(9, 9))
    transform[0, 1:] = 0.
    k = csr_matrix(transform.T @ transform)
    kg = csr_matrix(transform.T @ np.diag([-100., 40., 0., -2., -.25, 1., 2., 3., 4.]) @ transform)
    free = np.arange(1, 9)
    for scale in (1., 3.):
        pairs = solve(k, scale * kg, free, modes=2)
        np.testing.assert_allclose([p[0] * scale for p in pairs], [.5, 4.], rtol=1.e-11)
        for factor, v, error in pairs:
            assert error < 1.e-11
            np.testing.assert_allclose((k + scale * factor * kg)[1:, 1:] @ v, 0., atol=1.e-12)


def test_invalid_pencils_fail_explicitly():
    k, free = eye(7, format="csr"), np.arange(7)
    for kg in (k, k * 0.):
        with pytest.raises(RuntimeError, match="AFM-BUCKLING-004"):
            solve(k, kg, free)
    for kg in (diags(np.ones(6), 1, format="csr"), k * np.nan):
        with pytest.raises(ValueError, match="finite and symmetric"):
            solve(k, kg, free)
    with pytest.raises(ValueError, match="AFM-BUCKLING-003"):
        solve(k, -k, free[:2])


def test_explicit_bound_cannot_cancel_signed_off_diagonal(monkeypatch):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    k = csr_matrix([[5., -3.], [-3., 4.]])
    monkeypatch.setattr(operators, "assemble_matrix", lambda op: k)
    mass = SimpleNamespace(mass=np.array([2., 1.]))
    record = linear_solid_stability(None, mass, safety_factor=.75)
    assert record.spectral_radius_upper_bound == pytest.approx(7.)
    assert record.selected == pytest.approx(1.5 / np.sqrt(7.))
    for bad in (0., -1., np.nan):
        mass.mass[1] = bad
        with pytest.raises(ValueError, match="positive finite"):
            linear_solid_stability(None, mass)


def test_serial_dual_composition_and_parallel_rejection(monkeypatch):
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    comm = SimpleNamespace(size=1)
    space = SimpleNamespace(mesh=SimpleNamespace(comm=comm))
    field = SimpleNamespace(function_space=space, x=SimpleNamespace(array=np.ones(2)))
    force = _dual.assemble(field, lambda a: np.add.at(a, [0, 0, 1], [1., 2., -4.]), label="test")
    monkeypatch.setattr(operators.core, "assemble_vector", lambda op: op)
    other = np.array([1., 2.])
    result = DiscreteVectorSum(((2., force), (-1., other))).assemble_vector()
    np.testing.assert_array_equal(result, [5., -10.])
    np.testing.assert_array_equal(force, [3., -4.])
    with pytest.raises(ValueError, match="Incompatible"):
        _dual.accumulate(result, 1., np.zeros(1))
    comm.size = 2
    with pytest.raises(ValueError, match="one rank"):
        _dual.assemble(field, lambda a: None, label="test")
