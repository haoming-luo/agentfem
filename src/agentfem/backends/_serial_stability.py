# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Serial initial-stress pencil with a possibly indefinite geometric operator."""

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs, norm

from ._serial_linear import _factor


def critical_modes(stiffness, geometric, free, *, modes, tolerance, maximum_iterations,
                   target_factor=0.):
    """Shift-invert the pencil; check the original at lambda=shift+1/mu."""
    count = len(free)
    if count <= modes + 1:
        raise ValueError("AFM-BUCKLING-003: too few unconstrained DOFs for requested modes.")
    A = stiffness[free][:, free].tocsr()
    B = -geometric[free][:, free].tocsr()
    for name, matrix in (("elastic/base", A), ("geometric", B)):
        if not np.isfinite(matrix.data).all() or norm(matrix - matrix.T, np.inf) > (
                1.e-10 * max(1., norm(matrix, np.inf))):
            raise ValueError(f"Buckling {name} operator must be finite and symmetric.")
    if not B.count_nonzero():
        raise RuntimeError("AFM-BUCKLING-004: no geometric stiffness on free DOFs.")
    lu = _factor(A - target_factor*B if target_factor else A, slice(None))
    inverse = LinearOperator(A.shape, matvec=lambda x: lu.solve(B @ x), dtype=np.float64)
    # The product can be nonsymmetric even when both operators are symmetric.
    # At zero, largest real reciprocal selects the smallest positive load.
    # At a nonzero shift, retain both sides of the requested target.
    k = min(count - 2, max(modes * 2, modes + 4))
    try:
        values, vectors = eigs(
            inverse, k=k, which="LM" if target_factor else "LR", tol=tolerance,
            maxiter=maximum_iterations, v0=np.random.default_rng(0).normal(size=count),
        )
    except ArpackNoConvergence as exc:
        raise RuntimeError(
            "AFM-BUCKLING-004: reciprocal eigensolve did not converge."
        ) from exc
    accepted = []
    for mu, vector in zip(values, vectors.T):
        if not np.isfinite(mu) or mu == 0:
            continue
        factor = target_factor + 1. / mu
        if not np.isfinite(factor) or factor.real <= 0 or abs(factor.imag) > tolerance * max(1., factor.real):
            continue
        x = vector.real
        ax, bx = A @ x, factor.real * (B @ x)
        scale = np.linalg.norm(ax) + np.linalg.norm(bx)
        if not np.isfinite(scale) or scale <= 0:
            continue
        error = float(np.linalg.norm(ax - bx) / scale)
        if error <= max(1.e-8, 10 * tolerance):
            accepted.append((float(factor.real), x.copy(), error))
    accepted.sort(key=lambda item: abs(item[0] - target_factor))
    if len(accepted) < modes:
        raise RuntimeError(f"AFM-BUCKLING-004: accepted {len(accepted)} positive real modes; requested {modes}.")
    return accepted[:modes], len(values)
