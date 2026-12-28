# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Free Newton corrector: immutable load data and trial history."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from agentfem import solvers
from agentfem.backends._free_newton import solve_free_newton


@pytest.mark.parametrize("matrix", [np.asarray, csr_matrix])
def test_free_newton_constrained_and_backtracking(matrix):
    seen = []
    def assemble(u):
        seen.append(u.copy())
        return np.array([111.,u[1]**2-u[0]]),matrix([[0.,0.],[-1.,2*u[1]]]),u.copy()

    x0 = np.array([4.,.1])
    x, report = solve_free_newton(solvers.newton(), initial=x0, free=[1], assemble=assemble)
    assert report.converged and x[1] == pytest.approx(2.)
    assert len(seen) > report.iterations+1 and all(v[0]==4. for v in seen)
    np.testing.assert_array_equal(report.payload,x)
    np.testing.assert_array_equal(x0,[4.,.1])
    _, failed = solve_free_newton(solvers.newton(maximum_iterations=1),
                                  initial=x0, free=[1], assemble=assemble)
    assert not failed.converged
    np.testing.assert_array_equal(x0,[4.,.1])


def test_free_newton_domain_checks():
    def singular(u):
        return np.ones(1),np.zeros((1,1)),None
    for indices in ([-1],[0,0],[1]):
        with pytest.raises(ValueError,match="free DOF"):
            solve_free_newton(solvers.newton(),initial=[0],free=indices,assemble=singular)
    with pytest.raises(RuntimeError,match="supports"):
        solve_free_newton(solvers.newton(),initial=[0],free=[0],assemble=singular)
