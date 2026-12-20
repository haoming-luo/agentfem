# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit real serial LU selection. Never replace a requested factorization."""
from importlib import import_module

import numpy as np

from ._compiled_forms import UnsupportedForm


def mumps_context():
    try:
        return import_module("mumps").Context
    except (AttributeError, ImportError, OSError) as exc:
        raise UnsupportedForm(
            "Requested pc_factor_mat_solver_type=mumps needs python-mumps and mumps-seq "
            "in the serial runtime, or PETSc with MUMPS."
        ) from exc


def check_package(package):
    if package == "mumps":
        mumps_context()
    elif package is not None:
        raise UnsupportedForm(f"Explicit solver package {package!r} requires PETSc.")


def algebra(package):
    check_package(package)
    return "mumps.Context" if package else "scipy.sparse.linalg.splu"


def factorize(matrix, package=None):
    if package is None:
        from scipy.sparse.linalg import splu
        return splu(matrix.tocsc())
    check_package(package)
    from scipy.sparse import coo_matrix

    if (matrix.dtype != np.float64 or matrix.shape[0] != matrix.shape[1]
            or not matrix.shape[0] or max(matrix.shape[0], matrix.nnz) > np.iinfo(np.int32).max
            or not np.isfinite(matrix.data).all()):
        raise ValueError("Serial MUMPS requires a finite square real float64 matrix with 32-bit indices.")
    context = mumps_context()()
    # python-mumps expects a matrix, not a SciPy sparse array. Keep the
    # caller's storage untouched for independent residual checks.
    context.factor(coo_matrix(matrix))
    return context
