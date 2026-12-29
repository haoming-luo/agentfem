# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay discrete linear-solve checks without importing a numerical backend."""

from collections.abc import Mapping
from math import isfinite
from sys import float_info


def _require(condition, message):
    if not condition:
        raise ValueError(f"AFM-LINEAR-AUDIT: {message}")


def _norm(value):
    _require(
        type(value) in (float, int) and 0 <= value <= float_info.max,
        "expected a finite, non-negative measurement.",
    )
    return float(value)


def audit_linear_solve(record, *, solver, source, retry_from_zero=False):
    """Recheck a completed checked solve against independently declared policy.

    Pass a checked_solve record and the expected solver options dictionary.
    Use source=None for zero free DOFs or supply the expected seed identity.
    Returns charged work and residual utilization. Reject incomplete, rejected
    or inconsistent records. This checks arithmetic, not authenticity, fields,
    physical fidelity or whether the recorded operator was actually used.
    """
    _require(
        isinstance(solver, Mapping) and isinstance(record, Mapping), "expected records."
    )
    ksp = solver.get("ksp_type")
    _require(ksp in ("cg", "gmres"), "unsupported iteration.")
    cap = solver.get("max_it")
    _require(type(cap) is int and cap > 0, "invalid iteration budget.")
    rtol, atol = _norm(solver.get("rtol")), _norm(solver.get("atol"))
    _require(rtol > 0 and atol > 0, "tolerances must be positive.")
    _require(
        (
            source is None
            or (type(source) is str and source and source.strip() == source)
        )
        and type(retry_from_zero) is bool
        and (source is not None or not retry_from_zero),
        "invalid start policy.",
    )
    _require(
        "source" in record
        and record["source"] == source
        and record.get("criterion") == "unpreconditioned_l2_rhs"
        and record.get("pc_side") == ("right" if ksp == "gmres" else "left")
        and record.get("retry_from_zero") is retry_from_zero,
        "seed or solver policy mismatch.",
    )
    limit = max(atol, rtol * _norm(record.get("rhs_norm")))
    _require(
        isfinite(limit) and _norm(record.get("threshold")) == limit,
        "wrong residual threshold.",
    )
    attempts = record.get("attempts")
    _require(
        isinstance(attempts, list) and 1 <= len(attempts) <= 1 + int(retry_from_zero),
        "missing attempt or unauthorized retry.",
    )
    total = 0
    for index, row in enumerate(attempts):
        kind = "provided" if source is not None and not index else "zero_free"
        _require(
            isinstance(row, Mapping)
            and row.get("initial_guess") == kind
            and "ksp_residual" in row
            and "final_residual" in row,
            "invalid attempt or initial guess.",
        )
        _norm(row.get("initial_residual"))
        iterations = row.get("iterations")
        reason = row.get("converged_reason")
        _require(
            type(iterations) is int and 0 <= iterations <= cap,
            "invalid iteration count.",
        )
        _require(type(reason) is int, "missing KSP reason.")
        total += iterations
        # Non-finite residuals can only be recorded as null on a rejected try.
        reported = row["ksp_residual"]
        final = row["final_residual"]
        if reported is not None:
            _norm(reported)
        if final is not None:
            final = _norm(final)
        passed = (
            reason > 0 and reported is not None and final is not None and final <= limit
        )
        _require(
            row.get("accepted") is passed and passed == (index == len(attempts) - 1),
            "attempt failed or retry followed an accepted solution.",
        )
    _require(
        record.get("accepted") is True
        and type(record.get("total_iterations")) is int
        and record["total_iterations"] == total,
        "missing acceptance or uncharged iterations.",
    )
    return {
        "iterations": total,
        "retries": len(attempts) - 1,
        "residual_ratio": final / limit,
    }
