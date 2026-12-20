# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct factor choice is binding, including two-column tool corrections."""

import sys

import numpy as np
import pytest
from scipy.sparse import csr_array, csr_matrix

dolfinx = pytest.importorskip("dolfinx")

from agentfem.backends import _newton
from agentfem.backends._compiled_forms import UnsupportedForm
from agentfem.backends._local_lu import solve_columns
from agentfem.backends._serial_factor import SingularSystem, factorize


def test_unavailable_newton_solver_is_not_replaced(monkeypatch):
    monkeypatch.setitem(sys.modules, "mumps", None)
    for package in ("mumps", "superlu_dist"):
        with pytest.raises(UnsupportedForm, match=package):
            _newton.direct_policy({"pc_factor_mat_solver_type": package})


@pytest.mark.parametrize("storage", [csr_matrix, csr_array])
def test_mumps_multiple_rhs_and_singularity(monkeypatch, storage):
    pytest.importorskip("mumps")
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    matrix = storage([[2., 2.], [3., 5.]])
    rhs = np.eye(2)
    expected = np.array([[1.25, -.5], [-.75, .5]])
    policy = _newton.direct_policy({"pc_factor_mat_solver_type": "mumps"})
    assert _newton.equilibrium_info(policy)["algebra"] == "mumps.Context"
    factor = factorize(matrix, "mumps")
    assert factor.dtype == "d"
    np.testing.assert_allclose(factor.solve(rhs), expected, rtol=1.e-14)
    np.testing.assert_allclose(factor.solve(np.ones(2)), [.75, -.25], rtol=1.e-14)
    np.testing.assert_allclose(solve_columns(matrix, rhs, "mumps"), expected, rtol=1.e-14)
    np.testing.assert_array_equal(rhs, np.eye(2))
    np.testing.assert_array_equal(matrix.toarray(), [[2., 2.], [3., 5.]])
    with pytest.raises(ValueError, match="float64"):
        factorize(matrix.astype(np.float32), "mumps")
    for invalid in (storage((0, 0)), storage((2, 3)), storage([[np.inf]])):
        with pytest.raises(ValueError, match="square"):
            factorize(invalid, "mumps")
    with pytest.raises(SingularSystem):
        factorize(storage(np.ones((2, 2))), "mumps")


def test_free_and_anchored_bar(monkeypatch):
    from pathlib import Path
    pytest.importorskip("mumps")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    from verify_stiffness import verify_mumps_supports
    verify_mumps_supports()


def test_petsc_tool_columns_use_requested_factor(monkeypatch):
    """Both the displacement and tool directions must use the requested LU."""
    if not dolfinx.has_petsc:
        pytest.skip("PETSc reference path")
    from petsc4py import PETSc
    from agentfem import solvers
    if not PETSc.Sys.hasExternalPackage("mumps"):
        pytest.skip("PETSc without MUMPS")
    seen = []
    original = solvers.solve_matrix_system

    def record(*args, ksp, **kwargs):
        result = original(*args, ksp=ksp, **kwargs)
        seen.append((ksp.handle, ksp.getPC().getFactorSolverType()))
        return result

    monkeypatch.setattr(solvers, "solve_matrix_system", record)
    matrix = csr_matrix([[2., 2.], [3., 5.]])
    answer = solve_columns(matrix, np.eye(2), "mumps")
    np.testing.assert_allclose(answer, [[1.25, -.5], [-.75, .5]], rtol=1.e-14)
    assert len(seen) == 2 and seen[0] == seen[1] and seen[0][1] == "mumps"
