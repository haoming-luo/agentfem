# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct factor choice is binding, including two-column tool corrections."""

import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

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


def test_mumps_multiple_rhs_and_singularity(monkeypatch):
    pytest.importorskip("mumps")
    monkeypatch.setattr(dolfinx, "has_petsc", False)
    matrix = csr_matrix([[2., 2.], [3., 5.]])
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
    with pytest.raises(SingularSystem):
        factorize(csr_matrix(np.ones((2, 2))), "mumps")
