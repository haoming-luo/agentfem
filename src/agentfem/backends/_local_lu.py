# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Solve a local sparse system with multiple dense right-hand sides."""

from contextlib import ExitStack

import numpy as np


def solve_columns(matrix, rhs, package, *, spatial=False):
    from scipy.sparse.linalg import splu

    if package is None:
        # Order only the graph. The full nonsymmetric tangent is factored.
        return splu(matrix, permc_spec="MMD_AT_PLUS_A" if spatial else "COLAMD").solve(rhs)
    from ._cudss import PACKAGE
    if package != PACKAGE:
        import dolfinx
    if package == PACKAGE or not dolfinx.has_petsc:
        from ._serial_factor import SingularSystem, close_factor, factorize, residual_norm
        factor = None
        try:
            rhs = np.asarray(rhs)
            columns = rhs.shape[1] if rhs.ndim == 2 else 1
            factor = factorize(matrix, package, rhs_columns=columns)
            result = factor.solve(rhs)
            if package == PACKAGE:
                defects = matrix @ result - rhs
                for b, d in zip(rhs.reshape(len(rhs), -1).T,
                                defects.reshape(len(rhs), -1).T, strict=True):
                    scale = max(residual_norm(b), np.finfo(float).tiny)
                    if not np.isfinite(scale) or not residual_norm(d) <= 1.e-9 * scale:
                        raise RuntimeError("cuDSS failed the column residual check.")
            return result
        except SingularSystem as exc:
            raise RuntimeError(str(exc)) from exc
        finally:
            close_factor(factor)

    from petsc4py import PETSc
    from ..solvers import create_ksp, direct_solver, solve_matrix_system

    csr = matrix.tocsr()
    indices = (csr.indptr.astype(PETSc.IntType), csr.indices.astype(PETSc.IntType), csr.data)
    policy = direct_solver(package=package)
    with ExitStack() as resources:
        A = PETSc.Mat().createAIJ(size=csr.shape, csr=indices, comm=PETSc.COMM_SELF)
        resources.callback(A.destroy)
        ksp = create_ksp(A.comm, policy)
        resources.callback(ksp.destroy)
        x, b = A.createVecs()
        resources.callback(x.destroy)
        resources.callback(b.destroy)
        solution = np.empty_like(rhs)
        for column, target in zip(rhs.T, solution.T):
            b.array[:] = column
            solve_matrix_system(A, b, x, policy, ksp=ksp, raise_on_failure=True)
            target[:] = x.array
        return solution
