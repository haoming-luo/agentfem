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


def test_backtracking_reaches_decimal_minimum_without_crossing_it():
    reached = []

    def assemble(x):
        reached.append(x.item())
        return x - 1 + 4*x*x, np.array([[1 + 8*x.item()]]), None

    policy = solvers.NewtonSolverOptions(line_search_reduction=.7, minimum_step_length=.49)
    x, result = solve_free_newton(policy, initial=[0.], free=[0], assemble=assemble)
    assert result.converged
    assert reached[:4] == [0., 1., .7, .49]
    np.testing.assert_allclose(x, [(np.sqrt(17.) - 1.)/8.])


def test_free_newton_domain_checks():
    def singular(u):
        return np.ones(1),np.zeros((1,1)),None
    for indices in ([-1],[0,0],[1]):
        with pytest.raises(ValueError,match="free DOF"):
            solve_free_newton(solvers.newton(),initial=[0],free=indices,assemble=singular)
    with pytest.raises(RuntimeError,match="supports"):
        solve_free_newton(solvers.newton(),initial=[0],free=[0],assemble=singular)


def test_work_search_is_not_a_convergence_criterion():
    def assemble(x):
        a, b = x
        return np.array([a-1., b-4*a*a]), np.array([[1., 0.], [-8*a, 1.]]), x.copy()

    opts = dict(initial=[0., 0.], free=[0, 1], assemble=assemble)
    standard = solvers.NewtonSolverOptions(minimum_step_length=1.)
    x, rejected = solve_free_newton(standard, **opts)
    assert not rejected.converged
    np.testing.assert_array_equal(x, 0.)
    # The first step zeroes directional work but increases the residual from 1 to 4.
    limited = solvers.newton(line_search="directional_work", maximum_iterations=1)
    _, incomplete = solve_free_newton(limited, **opts)
    assert not incomplete.converged and incomplete.residual_norm == pytest.approx(4.)
    work = solvers.NewtonSolverOptions(line_search="directional_work", minimum_step_length=1.)
    x, accepted = solve_free_newton(work, **opts)
    assert accepted.converged and accepted.iterations == 2
    np.testing.assert_allclose(x, [1., 4.])
    np.testing.assert_array_equal(accepted.payload, x)


@pytest.mark.parametrize("curvature", [0., 3.])
def test_zero_initial_work_uses_residual_descent(curvature):
    def assemble(x, tail):
        a, b = x + tail
        # Skew tangent at the origin gives an exactly orthogonal correction.
        return [b-1., -a-curvature*b*b], [[0., 1.], [-1., -2*curvature*b]], None

    work = solvers.NewtonSolverOptions(line_search="directional_work", minimum_step_length=1.)
    x, outcome = solve_free_newton(work, initial=[0., 0.], free=[0, 1], assemble=assemble,
                                   compensated=True)
    assert outcome.converged == (curvature == 0.)
    np.testing.assert_array_equal(x, [0., 1. if outcome.converged else 0.])


def test_work_search_rejects_nonfinite_initial_work_before_trial():
    def assemble(x):
        assert x[0] == 0.
        return [-1.e100], [[1.e-150]], None  # finite norm and direction, overflowing dot

    x, attempt = solve_free_newton(solvers.newton(line_search="directional_work"),
                                   initial=[0.], free=[0], assemble=assemble)
    assert not attempt.converged and "non-finite" in attempt.rejection_reason
    np.testing.assert_array_equal(x, 0.)


def test_work_search_can_reject_a_smaller_residual_with_reversed_work():
    def assemble(x):
        a, b = x
        return [a-1.+3*a*a, 100*b-10.], [[1.+6*a, 0.], [0., 100.]], x.copy()

    # du=(1,.1): the norm drops from sqrt(101) to 3, but work flips from -2 to +3.
    work = solvers.NewtonSolverOptions(line_search="directional_work", minimum_step_length=1.)
    x, outcome = solve_free_newton(work, initial=[0., 0.], free=[0, 1], assemble=assemble)
    assert not outcome.converged
    np.testing.assert_array_equal(x, 0.)
    np.testing.assert_array_equal(outcome.payload, 0.)
