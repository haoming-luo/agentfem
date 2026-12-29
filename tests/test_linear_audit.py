# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct the acceptance decision without a PETSc or model dependency."""

import subprocess
import sys

import pytest

from agentfem.results import audit_linear_solve

PLAN = dict(ksp_type="cg", rtol=1e-9, atol=1e-12, max_it=10)
POLICY = dict(solver=PLAN, source="projection", retry_from_zero=True)


def observation():
    rejected = dict(
        initial_guess="provided",
        initial_residual=1.2,
        final_residual=3.0e-9,
        ksp_residual=1e-11,
        converged_reason=2,
        iterations=10,
        accepted=False,
    )
    return dict(
        accepted=True,
        criterion="unpreconditioned_l2_rhs",
        pc_side="left",
        rhs_norm=2.0,
        source="projection",
        retry_from_zero=True,
        threshold=2e-9,
        total_iterations=16,
        attempts=[
            rejected,
            {
                **rejected,
                "initial_guess": "zero_free",
                "iterations": 6,
                "accepted": True,
                "final_residual": 1e-9,
            },
        ],
    )


def test_offline_accounting_includes_failed_seed():
    record = observation()
    assert audit_linear_solve(record, **POLICY) == {
        "iterations": 16,
        "retries": 1,
        "residual_ratio": 0.5,
    }
    record["attempts"][0]["final_residual"] = None
    assert audit_linear_solve(record, **POLICY)["retries"] == 1
    with pytest.raises(ValueError):
        audit_linear_solve(record, solver=PLAN, source="projection")
    record["retry_from_zero"] = False
    with pytest.raises(ValueError):
        audit_linear_solve(record, solver=PLAN, source="projection")


@pytest.mark.parametrize(
    ("where", "key", "value"),
    [
        (None, "criterion", "preconditioned"),
        (None, "rhs_norm", 0.0),
        (None, "threshold", 3e-9),
        (None, "source", "other"),
        (None, "pc_side", "right"),
        (None, "retry_from_zero", 1),
        (None, "total_iterations", 6),
        (None, "total_iterations", 16.0),
        (None, "accepted", False),
        (None, "attempts", []),
        (0, "initial_residual", float("inf")),
        (0, "final_residual", 0.0),
        (0, "iterations", True),
        (1, "iterations", 11),
        (1, "initial_guess", "provided"),
        (1, "converged_reason", -1),
        (1, "converged_reason", True),
        (1, "final_residual", 2.1e-9),
        (1, "final_residual", float("nan")),
        (1, "ksp_residual", None),
        (1, "accepted", 1),
    ],
)
def test_inconsistent_attempts_cannot_pass(where, key, value):
    record = observation()
    dest = record if where is None else record["attempts"][where]
    dest[key] = value
    with pytest.raises(ValueError, match="AFM-LINEAR-AUDIT"):
        audit_linear_solve(record, **POLICY)


def test_no_backend_import():
    code = """
import sys
from agentfem import results
assert results.audit_linear_solve(**%r)["iterations"] == 16
assert not set(sys.modules).intersection({"dolfinx", "torch", "petsc4py", "mpi4py", "ufl"})
""" % dict(record=observation(), **POLICY)
    subprocess.run([sys.executable, "-c", code], check=True, timeout=20)
