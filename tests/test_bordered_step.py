import numpy as np
import pytest

from agentfem.operators._bordered_step import bordered_step


def test_nonsymmetric_balance_matches_full_system_with_one_solve():
    k = np.array([[3.0, -2.0], [1.0, 4.0]])
    r, c, b = np.array([2.0, 3.0]), np.array([-1.0, 1.0]), np.array([3.0, 1.0])
    calls = []

    def solve(rhs):
        calls.append(rhs.shape)
        return np.linalg.solve(k, rhs)

    u, h = bordered_step(solve, r, c, b, 2.0, -5.0)
    matrix = np.block([[k, c[:, None]], [b[None, :], np.array([[2.0]])]])
    np.testing.assert_allclose(matrix @ np.r_[u, h], -np.r_[r, -5.0])
    assert calls == [(2, 2)]


def test_redundant_balance_rejected():
    v = np.ones(1)
    with pytest.raises(RuntimeError, match="Singular"):
        bordered_step(lambda rhs: rhs, v, v, v, 1.0, 0.0)
