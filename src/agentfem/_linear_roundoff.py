# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Roundoff certificate for a cancelling sparse matrix-vector product."""
import numpy as np


def row_roundoff(defect, rhs, absolute_action, nnz):
    """Bound each row as in LAPACK DGERFS: (nz+1) eps (|A| |x| + |b|).

    Only valid together with the scaled residual when the unscaled load norm
    is too small. A large entry in another row cannot mask a bad equation.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scale = absolute_action + np.abs(rhs)
        error = np.abs(defect) / np.where(scale == 0., 1., scale)
    if (not np.isfinite(scale).all() or np.any((scale == 0.) & (defect != 0.))
            or not np.all(error <= (nnz + 1) * np.finfo(float).eps)):
        return np.inf
    return float(error.max(initial=0.))


def distributed_roundoff(matrix, x, rhs, defect):
    """Use PETSc's existing column exchange; no dense or gathered system."""
    from mpi4py import MPI
    from ._mpi_collectives import object_allreduce

    ptr, col, values = matrix.getValuesCSR()
    absolute = matrix.duplicate()
    mag = action = None
    try:
        absolute.setValuesCSR(ptr, col, np.abs(values))
        absolute.assemble()
        mag = x.copy()
        mag.abs()
        action = rhs.duplicate()
        absolute.mult(mag, action)
        error = row_roundoff(defect.array_r, rhs.array_r, action.array_r, np.diff(ptr))
        return object_allreduce(matrix.comm.tompi4py(), error, op=MPI.MAX)
    finally:
        for item in (action, mag, absolute):
            if item is not None:
                item.destroy()
