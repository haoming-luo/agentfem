# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Sparse direct factors for assembled, one-rank, real systems."""

import numpy as np
from scipy.linalg import norm
from scipy.sparse.linalg import splu

from ._form_pack import UnsupportedForm
from . import _cudss


def direct_options():
    from ..solvers import direct_solver
    return (direct_solver(), direct_solver(package="mumps"), direct_solver(package=_cudss.PACKAGE))


def close_factor(factor):
    close = getattr(factor, "close", None)
    if callable(close):
        close()


class SingularSystem(ValueError):
    """An installed form is available but its restraints do not define a solution."""

    agentfem_code = "AFM-SERIAL-SINGULAR"


def _provider(package):
    if package != "mumps":
        raise UnsupportedForm(f"Explicit solver package {package!r} requires PETSc.")
    try:
        from mumps import Context, MUMPSError
    except (ImportError, OSError) as exc:
        raise UnsupportedForm(
            "MUMPS requested. Install python-mumps with mumps-seq or use PETSc with MUMPS."
        ) from exc
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1:
        raise UnsupportedForm("Use PETSc for distributed MUMPS solves.")
    return Context, MUMPSError


def algebra(package):
    if package is None:
        return "scipy.sparse.linalg.splu"
    if package == _cudss.PACKAGE:
        _cudss.require_serial()
        _cudss.driver()
        return _cudss.ALGEBRA
    _provider(package)
    return "mumps.Context"


def residual_norm(vector):
    """BLAS scaled Euclidean norm for a single FP64 load or defect."""
    return float(norm(vector, check_finite=False)) if vector.size else 0.


class EquilibratedLU:
    """Solve D A D y = D b, x = D y for mixed units and a nonzero diagonal."""

    def __init__(self, matrix):
        diag = np.abs(matrix.diagonal())
        if not np.isfinite(diag).all() or np.any(diag == 0):
            raise SingularSystem("Expected a finite nonzero diagonal for equilibration.")
        self.scale = d = 1. / np.sqrt(diag)
        # Positive congruence preserves inertia, including rigid body modes.
        self.factor = factorize(matrix.multiply(d[:, None]).multiply(d))

    def solve(self, rhs):
        d = self.scale if rhs.ndim == 1 else self.scale[:, None]
        return d * self.factor.solve(d * rhs)


def factorize(matrix, package=None, *, rhs_columns=1):
    """Factor once, including for nonsymmetric tangents and multiple RHS."""
    if package is None:
        try:
            factor = splu(matrix.tocsc())
        except RuntimeError as exc:
            raise SingularSystem("Factorization failed; check supports.") from exc
        pivots = np.abs(factor.U.diagonal())
        if (not np.isfinite(pivots).all()
                or pivots.min() <= np.finfo(float).eps * pivots.size * pivots.max()):
            raise SingularSystem("Near singular matrix; check supports.")
        return factor
    if package == _cudss.PACKAGE:
        return _cudss.CudaFactor(matrix, rhs_columns=rhs_columns)
    Context, MUMPSError = _provider(package)
    # The sequential binding converts row and column numbers to MUMPS_INT.
    # Reject out-of-range inputs before conversion or native allocation.
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]
            or max(matrix.shape[0], matrix.nnz) > np.iinfo(np.int32).max
            or matrix.dtype != np.float64 or not np.isfinite(matrix.data).all()):
        raise ValueError("MUMPS requires a finite square float64 system with 32-bit indices.")
    context = Context()
    context.set_matrix(matrix)
    # python-mumps exposes one-based Fortran controls. Do not accept
    # a solution to a deficient system, even with a compatible RHS.
    instance = context.mumps_instance
    instance.icntl[24] = 1
    try:
        context.factor()
    except MUMPSError as exc:
        if instance.infog[1] not in (-6, -10):
            raise
        raise SingularSystem("MUMPS factorization failed; check supports.") from exc
    if instance.infog[28]:
        raise SingularSystem("MUMPS detected null pivots; check supports.")
    # Cancellation can leave a free rigid mode just above the native null
    # threshold. Apply the same relative pivot floor as the default LU to
    # MUMPS' own scaled factors, without perturbing any of its pivots.
    smallest, largest = instance.rinfog[20], instance.rinfog[21]
    if (not np.isfinite(smallest) or not np.isfinite(largest)
            or smallest <= np.finfo(float).eps * matrix.shape[0] * largest):
        raise SingularSystem("Near singular MUMPS matrix; check supports.")
    return context
