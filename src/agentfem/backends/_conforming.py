# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-rank assembly of variational blocks on a common nodal space."""

import numpy as np

from ._serial_factor import factorize


def _matrix(op):
    from scipy.sparse import csr_matrix

    A = op.assemble_matrix()
    if not hasattr(A, "getValuesCSR"):
        return A.tocoo()
    try:
        ptr, col, data = A.getValuesCSR()
        return csr_matrix((data, col, ptr), shape=A.getSize(), copy=True).tocoo()
    finally:
        A.destroy()


def _vector(op):
    b = op.assemble_vector()
    if isinstance(b, np.ndarray):
        return b
    try:
        return b.array.copy()
    finally:
        b.destroy()


def _trace_solve(K, free, U, rhs, trace, tolerance):
    """Exact homogeneous trace constraints after lifting prescribed values."""
    from scipy.sparse import bmat

    active = trace[:, free].getnnz(axis=1) > 0
    dual = np.zeros_like(U)
    multiplier = np.zeros(len(active))
    lift_norm = 0.
    if len(free):
        A = K[free][:, free]
        if active.any():
            # Express both unknowns in field units. The same scale multiplies
            # both constraint blocks; this is not a penalty.
            rows = trace[active]
            weights = abs(rows[:, free]) @ np.abs(A.diagonal())
            C = rows.multiply(weights[:, None]).tocsr()
            B = C[:, free]
            system = bmat([[A, B.T], [B, None]], format="csc")
            lift = -(C @ U)
            lift_norm = np.linalg.norm(lift)
            x = factorize(system).solve(np.concatenate((rhs, lift)))
            U[free] = x[:len(free)]
            multiplier[active] = x[len(free):]
            dual = C.T @ multiplier[active]
        else:
            U[free] = factorize(A).solve(rhs)
    # Include rows entirely prescribed by the caller. A reaction cannot
    # repair incompatible Dirichlet data.
    # A shared temperature offset must not loosen the relative test.
    # Only roundoff scales with absolute values. Scaled multipliers also
    # carry field units when a loaded face is constrained to zero.
    corners = U[trace.indices]
    starts = trace.indptr[:-1]
    span = np.maximum.reduceat(corners, starts) - np.minimum.reduceat(corners, starts)
    roundoff = 32*np.finfo(float).eps*(abs(trace) @ np.abs(U) + np.abs(multiplier))
    bound = roundoff + tolerance * np.where(active, span, 0.)
    if not np.all(np.isfinite(bound) & (np.abs(trace @ U) <= bound)):
        raise ValueError("AFM-BLOCK-TRACE: incompatible prescribed values or trace residual.")
    return dual, lift_norm


def solve_blocks(blocks, size, prescribed, tolerance, *, check_constant_mode=False, trace=None):
    """Identify DOFs by injection and lift strong conditions before factoring."""
    from scipy.sparse import coo_matrix, csr_matrix

    K = csr_matrix((size, size))
    F = np.zeros(size)
    for mapping, stiffness, force in blocks:
        if stiffness is not None:
            A = _matrix(stiffness)
            if np.iscomplexobj(A.data) or not np.isfinite(A.data).all():
                raise ValueError("Conforming serial assembly requires finite real scalars.")
            K += coo_matrix((A.data, (mapping[A.row], mapping[A.col])), shape=K.shape).tocsr()
        if force is not None:
            load = _vector(force)
            if np.iscomplexobj(load) or not np.isfinite(load).all():
                raise ValueError("Conforming serial loads must be finite and real.")
            F[mapping] += load
    fixed = np.array(list(prescribed), dtype=int)
    if check_constant_mode:
        # A floating pure-diffusion component can return a plausible zero
        # residual despite not having a unique temperature.
        from scipy.sparse.csgraph import connected_components

        K.eliminate_zeros()
        components, labels = connected_components(K, directed=False)
        anchored = np.zeros(components, dtype=bool)
        anchored[labels[fixed]] = True
        if not anchored.all():
            ones = np.ones(size)
            active = np.abs(K @ ones) > 64*np.finfo(float).eps*(abs(K) @ ones)
            anchored[labels[active]] = True
            if not anchored.all():
                raise ValueError("Each diffusion component needs a prescribed value or positive reaction.")
    free = np.setdiff1d(np.arange(size), fixed)
    U = np.zeros(size)
    U[fixed] = list(prescribed.values())
    rhs = (F-K@U)[free]
    dual = lift_norm = 0.
    if trace is not None:
        dual, lift_norm = _trace_solve(K, free, U, rhs, trace, tolerance)
    elif len(free):
        U[free] = factorize(K[free][:, free]).solve(rhs)
    internal = K@U
    residual = internal-F+dual
    scale = max(np.linalg.norm(rhs), np.linalg.norm(F), lift_norm, np.finfo(float).tiny)
    error = float(np.linalg.norm(residual[free])/scale)
    if (not np.isfinite(U).all() or not np.isfinite(residual).all()
            or not np.isfinite(scale) or not np.isfinite(error) or error > tolerance):
        raise ValueError(f"Conforming solve failed free-DOF equilibrium: {error:g}.")
    reaction = np.zeros(size)
    reaction[fixed] = residual[fixed]
    return U, F, reaction, float(U@internal/2), error
