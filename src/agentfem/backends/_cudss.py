# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional NVIDIA sparse LU. Host CSR in, independently checked host vectors out."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import numpy as np

from ..dependencies import CudaUnavailable

PACKAGE = "nvidia_cudss"
ALGEBRA = "nvmath.sparse.advanced.DirectSolver"


_measurements = ContextVar("cudss_measurements", default=None)


@contextmanager
def measure():
    """Count host operations within a qualification run, including rejected trials.

    Bytes describe CSR and dense operands passed at the host API boundary,
    excluding plan placeholders. These are not PCIe or device allocator stats.
    Reuses count symbolic-only hits. Numeric hits skip matrix reset and
    factorization. Reused indices count host arrays shared between consecutive
    reduced matrices. Times are wall times for host calls, not isolated kernels.
    """
    stats = dict(plans=0, reuses=0, factorizations=0, solves=0, refinements=0, load_columns=0, frees=0,
                 csr_bytes=0, rhs_bytes=0, result_bytes=0, plan_ms=0., factor_ms=0.,
                 solve_ms=0., residual_ms=0., max_backward_error=0.,
                 reduction_builds=0, reduction_reuses=0, reused_index_bytes=0, numeric_reuses=0,
                 prepare_ms=0., reset_matrix_ms=0., free_ms=0., validated_resets=0,
                 blocked_reuses=0, setup_ms=0., analysis_ms=0., reset_rhs_ms=0.)
    token = _measurements.set(stats)
    try:
        yield stats
    finally:
        _measurements.reset(token)


def uses_cuda(options):
    return getattr(options, "factor_solver_type", None) == PACKAGE


def require_serial():
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1:
        raise CudaUnavailable("nvidia_cudss requires one rank. Use PETSc for MPI.")


def driver():
    try:
        from nvmath.sparse.advanced import DirectSolver
    except (ImportError, OSError, RuntimeError) as exc:
        raise CudaUnavailable(
            "nvidia_cudss requires a compatible NVIDIA driver, nvmath-python and cuDSS. "
            "Use direct_solver() for the default CPU path."
        ) from exc
    return DirectSolver


def _check_matrix(matrix):
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]
            or matrix.dtype != np.float64):
        raise ValueError("cuDSS requires a nonempty square float64 matrix.")


def _canonical(matrix):
    from scipy.sparse import csr_matrix

    _check_matrix(matrix)
    a = csr_matrix(matrix, copy=True)
    a.check_format(full_check=True)
    a.sum_duplicates()
    a.sort_indices()
    a.eliminate_zeros()
    return a


class _FreeRows:
    """One exact map from the assembled CSR or BSR to the free Newton equations.

    Keep stored locations even when a tangent entry happens to vanish.
    The only operand gathered each correction is a new array of values.
    Neither input buffers nor a reference to the full matrix survive.
    """

    def __init__(self, matrix, free):
        from scipy.sparse import bsr_matrix, csr_matrix

        self.free = free.copy()
        self.layout = matrix.data.shape[1:]
        self.indptr, self.indices = matrix.indptr.copy(), matrix.indices.copy()
        # Slice entry numbers once. Construct from raw arrays so stale SciPy
        # canonicality flags cannot hide reordered columns or duplicates.
        dtype = np.int64 if matrix.data.size > np.iinfo(np.int32).max else np.int32
        positions = np.arange(matrix.data.size, dtype=dtype).reshape(matrix.data.shape)
        constructor = bsr_matrix if self.layout else csr_matrix
        marker = constructor((positions, self.indices, self.indptr), shape=matrix.shape)
        marker.check_format(full_check=True)
        # Expand block offsets only on a cache miss. The map can remove
        # individual displacement components inside a block.
        self.entries = marker.tocsr()[free][:, free]
        self.entries.sort_indices()

    def matches(self, matrix, free):
        return (self.layout == matrix.data.shape[1:]
                and self.indptr.dtype == matrix.indptr.dtype and self.indices.dtype == matrix.indices.dtype
                and np.array_equal(self.free, free) and np.array_equal(self.indptr, matrix.indptr)
                and np.array_equal(self.indices, matrix.indices))

    def gather(self, matrix):
        from scipy.sparse import csr_matrix

        entries = self.entries
        values = matrix.data.ravel()[entries.data]
        # A canonical stencil can share its offsets and column indices.
        # Duplicates must be summed on a private graph, never on the map.
        a = csr_matrix((values, entries.indices, entries.indptr), shape=entries.shape)
        if not entries.has_canonical_format:
            a = a.copy()
            a.sum_duplicates()
        return a


def _backward_error(matrix, row_norms, x, b):
    """Check each equation of each load, independently of row units.

    Reject gross row errors immediately. A large unknown in a different
    block can still hide a failed equation. Check suspect rows against
    |A| |x| + |b| (componentwise backward error, LAPACK DGERFS) and
    return the signed defect only if a correction is needed.
    """
    tol = 1.e-9
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        defect = b - matrix @ x
        magnitude = np.abs(defect)
        loads = np.abs(b)
        xnorm, bnorm = np.max(np.abs(x), axis=0), np.max(loads, axis=0)
        rows = row_norms if x.ndim == 1 else row_norms[:, None]
        scale = np.maximum(rows * xnorm, loads)
        error = magnitude / np.where(scale == 0., 1., scale)
    if (not np.isfinite(scale).all() or not (error <= tol).all()
            or np.any((bnorm == 0.) & (xnorm != 0.))):
        raise RuntimeError("cuDSS failed the backward residual check.")

    # A homogeneous equation can be zero to working precision even if
    # its local denominator is also near zero. Do not spend a second
    # sparse product on roundoff or a load-relative pass.
    limit = np.where(loads == 0., 8 * np.finfo(float).eps * scale, tol * loads)
    if np.any(magnitude > limit):
        # Only the absolute coefficients need new storage. Share the CSR graph.
        absolute = type(matrix)((np.abs(matrix.data), matrix.indices, matrix.indptr),
                                shape=matrix.shape, copy=False)
        with np.errstate(over="ignore", invalid="ignore"):
            local = absolute @ np.abs(x) + loads
        if not np.isfinite(local).all():
            raise RuntimeError("cuDSS residual scale overflowed.")
        if np.any(magnitude > np.maximum(limit, tol * local)):
            return float(error.max()), defect
    return float(error.max()), None


class CudaFactor:
    """Own one FP64 plan. Only unchanged CSR structure may reuse analysis."""

    def __init__(self, matrix=None, *, rhs_columns=1):
        require_serial()
        if (isinstance(rhs_columns, bool) or not isinstance(rhs_columns, (int, np.integer))
                or rhs_columns < 1):
            raise ValueError("Expected a positive integer load column count.")
        self._columns = int(rhs_columns)
        self._solver = self._matrix = self._reduction = None
        if matrix is not None:
            self.refactor(matrix)

    def _matches(self, a):
        if self._matrix is None:
            return False
        graph = self._matrix.indptr, self._matrix.indices
        return all(old.dtype == new.dtype and np.array_equal(old, new)
                   for old, new in zip(graph, (a.indptr, a.indices), strict=True))

    def _free_rows(self, matrix, free):
        _check_matrix(matrix)
        fmt = getattr(matrix, "format", None)
        if (fmt not in ("csr", "bsr") or not isinstance(free, np.ndarray)
                or free.dtype != bool or free.shape != (matrix.shape[0],) or not free.any()
                or matrix.data.ndim != (1 if fmt == "csr" else 3)
                or matrix.data.shape[:1] != matrix.indices.shape):
            raise ValueError("Expected an assembled CSR or BSR matrix and a nonempty free-DOF mask.")
        if self._reduction is not None and self._reduction.matches(matrix, free):
            return self._reduction
        return _FreeRows(matrix, free)

    def _reset(self, **operand):
        # nvmath's fast replacement requires identical type, layout and graph.
        # The only inputs here are our own checked FP64 CSR and Fortran loads.
        reset = getattr(self._solver, "reset_operands_unchecked", None)
        if reset is None:
            self._solver.reset_operands(**operand)
        else:
            reset(**operand)
            stats = _measurements.get()
            if stats is not None:
                stats["validated_resets"] += 1

    def refactor(self, matrix, *, free=None, reuse_numeric=False):
        """Prepare an owned CSR. Opt in to exact reuse for successive corrections."""
        from ._serial_factor import SingularSystem

        try:
            stats = _measurements.get()
            start = perf_counter()
            reduction = None if free is None else self._free_rows(matrix, free)
            a = _canonical(matrix) if reduction is None else reduction.gather(matrix)
            # A different free set or full stencil can produce the very same
            # reduced graph. Compare the *owned* last successful operand only.
            # A retained map has already matched the storage layout, every
            # index and mask bit. Its reduction (including duplicate coalescing)
            # is deterministic even for entries whose values cross zero.
            reuse = reduction is self._reduction and (reduction is not None or self._matches(a))
            if stats is not None and reuse and reduction is not None and reduction.layout:
                stats["blocked_reuses"] += 1
            if reuse and reuse_numeric and np.array_equal(
                    a.data.view(np.uint64), self._matrix.data.view(np.uint64)):
                # The row norms, pivots and finite checks still apply exactly.
                # Every RHS still goes through the componentwise residual test.
                if stats is not None:
                    stats["numeric_reuses"] += 1
                    stats["prepare_ms"] += 1000 * (perf_counter() - start)
                    stats["reduction_reuses"] += int(reduction is not None)
                return
            if not np.isfinite(a.data).all():
                raise ValueError("cuDSS requires finite entries.")
            if not np.diff(a.indptr).all():
                raise SingularSystem("Empty stiffness row; check supports.")
            with np.errstate(over="ignore"):
                rows = np.add.reduceat(np.abs(a.data), a.indptr[:-1])
            if not rows.all():
                raise SingularSystem("Empty stiffness row; check supports.")
            if not np.isfinite(rows.max()):
                raise ValueError("cuDSS matrix infinity norm overflowed.")
            if stats is not None:
                stats["prepare_ms"] += 1000 * (perf_counter() - start)
                if reduction is not None:
                    stats["reduction_reuses" if reuse else "reduction_builds"] += 1
                    if reuse and (np.shares_memory(a.indices, self._matrix.indices)
                                  and np.shares_memory(a.indptr, self._matrix.indptr)):
                        stats["reused_index_bytes"] += a.indptr.nbytes + a.indices.nbytes
            if reuse:
                start = perf_counter()
                self._reset(a=a)
                if stats is not None:
                    stats["reset_matrix_ms"] += 1000 * (perf_counter() - start)
                    stats["reuses"] += 1
            else:
                self.close()
                start = perf_counter()
                self._size = a.shape[0]
                shape = (self._size, self._columns) if self._columns > 1 else (self._size,)
                self._solver = driver()(a, np.zeros(shape, order="F"), execution="cuda")
                constructed = perf_counter()
                self._solver.plan()
                if stats is not None:
                    stats["plans"] += 1
                    planned = perf_counter()
                    stats["setup_ms"] += 1000 * (constructed - start)
                    stats["analysis_ms"] += 1000 * (planned - constructed)
                    stats["plan_ms"] += 1000 * (planned - start)
            # A matching graph says nothing about the new tangent values.
            start = perf_counter()
            info = self._solver.factorize()
            if stats is not None:
                stats["factor_ms"] += 1000 * (perf_counter() - start)
                stats["factorizations"] += 1
                stats["csr_bytes"] += a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
            if info.info:
                raise RuntimeError(f"cuDSS factorization error {info.info}.")
            if info.npivots:
                raise SingularSystem("cuDSS perturbed a pivot; check supports or scaling.")
            pivots = np.abs(info.diag)
            if (pivots.shape != (a.shape[0],) or not np.isfinite(pivots).all()
                    or pivots.min() <= np.finfo(float).eps * pivots.size * pivots.max()):
                raise SingularSystem("Near singular cuDSS matrix; check supports.")
            self._matrix, self._row_norms, self._reduction = a, rows, reduction
        except BaseException:
            self.close()
            raise

    def solve(self, rhs):
        if self._solver is None:
            raise RuntimeError("cuDSS factor is closed.")
        b = np.asarray(rhs)
        if (b.dtype != np.float64 or b.ndim not in (1, 2)
                or b.shape[0] != self._size or not b.size
                or not np.isfinite(b).all()):
            raise ValueError("Expected one or more finite float64 load columns.")
        if self._columns > 1 and b.shape != (self._size, self._columns):
            raise ValueError("The load block must match the planned column count.")
        try:
            if self._columns > 1 or b.ndim == 1:
                return self._solve_slot(b)
            # A prepared vector plan can also accept an arbitrary number of loads.
            return np.column_stack([self._solve_slot(column) for column in b.T])
        except BaseException:
            # A backend fault may invalidate operands or internal device state.
            self.close()
            raise

    def _solve_slot(self, values):
        x, defect = self._checked_solve(values)
        if defect is not None:
            x, defect = self._checked_solve(values, correction=(x, defect))
            if defect is not None:
                raise RuntimeError("cuDSS failed the componentwise residual check after refinement.")
        return x

    def _checked_solve(self, load, *, correction=None):
        prior, values = (None, load) if correction is None else correction
        # nvmath fixes both shape and strides at plan time. Own the operand,
        # even when a caller passes a read-only or reversed view.
        start = perf_counter()
        self._reset(b=values.copy(order="F"))
        ready = perf_counter()
        x = self._solver.solve()
        solved = perf_counter()
        if self._solver.factorization_info.info:
            raise RuntimeError("cuDSS reported a device error during solve.")
        if (not isinstance(x, np.ndarray) or x.shape != values.shape
                or x.dtype != np.float64 or not np.isfinite(x).all()):
            raise RuntimeError("Invalid cuDSS result.")
        # A correction must satisfy the original system after rounding.
        if prior is not None:
            x = prior + x
        error, defect = _backward_error(self._matrix, self._row_norms, x, load)
        stats = _measurements.get()
        if stats is not None:
            stats["residual_ms"] += 1000 * (perf_counter() - solved)
            stats["solve_ms"] += 1000 * (solved - start)
            stats["reset_rhs_ms"] += 1000 * (ready - start)
            stats["max_backward_error"] = max(stats["max_backward_error"], error)
            stats["solves"] += 1
            stats["refinements"] += int(correction is not None)
            stats["load_columns"] += self._columns
            stats["rhs_bytes"] += values.nbytes
            stats["result_bytes"] += x.nbytes
        return x.copy(), defect

    def close(self):
        self._matrix = self._row_norms = self._reduction = None
        if self._solver is not None:
            solver, self._solver = self._solver, None
            start = perf_counter()
            solver.free()
            stats = _measurements.get()
            if stats is not None:
                stats["free_ms"] += 1000 * (perf_counter() - start)
                stats["frees"] += 1
