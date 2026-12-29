# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Serial Newton adapter for assembled, constrained section systems."""

import numpy as np
from scipy.sparse import csr_matrix

from ..kernel._incremental_runtime import NewtonCorrection, NewtonEvaluation, run_newton_attempt
from ..solvers import NewtonSolverOptions, direct_solver
from ._newton import _LineSearch
from ._serial_factor import SingularSystem, factorize


def check_free_policy(policy):
    if not isinstance(policy, NewtonSolverOptions) or policy.linear_solver != direct_solver():
        raise ValueError("The serial section solver requires solvers.newton with default direct LU.")
    if not policy.error_if_not_converged:
        raise ValueError("Section steps must reject unconverged increments.")


def solve_free_newton(policy, *, initial, free, assemble, compensated=False):
    """Use the shared Newton lifecycle; leave history commit to the caller.

    assemble(x) must compute (full residual, full tangent, trial payload)
    from an immutable committed state. Only free components of a private copy
    of initial are corrected. Check outcome.converged before accepting either
    the returned iterate or outcome.payload. In compensated mode the
    assembler receives (x, tail) and can recover small relative motions
    before adding in the low part. Both arrays are trial workspaces.
    """
    check_free_policy(policy)
    x = np.array(initial, dtype=float, copy=True)
    free = np.asarray(free)
    if (x.ndim != 1 or not np.isfinite(x).all() or free.ndim != 1
            or free.dtype.kind not in "iu" or np.unique(free).size != free.size
            or np.any(free < 0) or np.any(free >= len(x))):
        raise ValueError("Expected finite initial vector and distinct free DOF indices.")

    tail = np.zeros_like(x) if compensated else None

    def evaluate():
        residual, tangent, payload = assemble(x, tail) if compensated else assemble(x)
        r = np.asarray(residual, dtype=float)
        K = csr_matrix(tangent, dtype=float)
        if (r.shape != x.shape or K.shape != (x.size, x.size)
                or not np.isfinite(r).all() or not np.isfinite(K.data).all()):
            raise ValueError("Invalid assembled section residual or tangent.")
        return NewtonEvaluation(payload, (r[free], K), float(np.linalg.norm(r[free])))

    def correct(current, iteration):
        r, K = current.residual
        if not np.isfinite(current.residual_norm):
            return NewtonCorrection(False, step_length=0., rejection_reason="non-finite residual")
        try:
            du = factorize(K[free][:, free]).solve(-r)
        except SingularSystem as exc:
            raise RuntimeError(str(exc)) from exc
        search = _LineSearch(policy, du, r, current.residual_norm)
        if not np.isfinite(search.initial):
            return NewtonCorrection(False, step_length=0., rejection_reason="non-finite directional work")
        base = x[free]
        if compensated:
            from ..kernel._local_gradient import compensated_add
            low = tail[free]
        for alpha in search.lengths(policy):
            if compensated:
                x[free], tail[free] = compensated_add(base, low + alpha*du)
            else:
                x[free] = base + alpha*du
            candidate = evaluate()
            if policy.line_search in {None, "basic"} or search.decreases(
                    candidate.residual[0], candidate.residual_norm):
                return NewtonCorrection(True, step_length=alpha, next_evaluation=candidate)
        x[free] = base
        if compensated:
            tail[free] = low
        return NewtonCorrection(False, step_length=0., rejection_reason="No descent on free DOFs.")

    outcome = run_newton_attempt(policy, evaluate=evaluate, correct=correct, release=lambda _: None)
    return x, outcome
