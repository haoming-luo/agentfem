# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""One reviewed release, one explicit cohort and one dedicated call allowance."""

import json

from ..provenance import content_fingerprint
from ._field_gate import _checked, _pin
from .decision_audit import audit_field_decisions
from .routing import FieldDecision, SolveBudget

_SCHEMA = "agentfem.field-run.v1"


def _snapshot(value):
    return json.loads(json.dumps(value, allow_nan=False))


def record_fields(
    channel, result, decisions, *, expected_requests, evaluation, budget, direct_checks
):
    from ..results import SimulationResult

    if not isinstance(result, SimulationResult):
        raise TypeError("Expected a SimulationResult.")
    if "field_run" in result.metadata:
        raise ValueError("A field run is already recorded.")
    if budget is not None and not isinstance(budget, SolveBudget):
        raise TypeError("Use the dedicated SolveBudget or None for no permission.")
    rows = []
    token = budget._token if budget is not None else None
    for decision in decisions:
        if not isinstance(decision, FieldDecision):
            raise TypeError("Expected decisions from the same release.")
        if decision._budget_token is not token:
            raise ValueError(
                "Provide the same dedicated budget used to route all decisions."
            )
        rows.append(decision.summary())
    if isinstance(expected_requests, str):
        raise TypeError("Provide the planned request IDs.")
    if direct_checks is not None and not isinstance(direct_checks, dict):
        raise TypeError("Provide checks keyed by request ID.")
    record = _snapshot(
        {
            "schema": _SCHEMA,
            "release": channel.summary(),
            "evaluation": evaluation,
            "requests": list(expected_requests),
            "decisions": rows,
            "direct_checks": {} if direct_checks is None else direct_checks,
            "budget": None if budget is None else budget.summary(),
        }
    )
    pin = content_fingerprint(record)
    record["run_id"] = pin
    # No partial metadata on invalid evidence or an out-of-date journal.
    field_run_summary(record, expected_run=pin)
    result.metadata["field_run"] = record
    return pin


def _summary(record, expected, iid_confidence):
    from .releases import ModelReleases

    if (
        record.pop("run_id") != expected
        or content_fingerprint(record) != expected
        or record["schema"] != _SCHEMA
        or set(record)
        != {
            "schema",
            "requests",
            "release",
            "evaluation",
            "decisions",
            "direct_checks",
            "budget",
        }
        or type(record["requests"]) is not list
        or type(record["decisions"]) is not list
        or type(record["direct_checks"]) is not dict
    ):
        raise ValueError("Unexpected field run or changed evidence.")
    rows = record["decisions"]
    audit = audit_field_decisions(
        rows,
        expected_requests=record["requests"],
        direct_checks=record["direct_checks"],
        iid_confidence=iid_confidence,
    )
    for request in record["requests"]:
        _pin(request)
    active = ModelReleases.replay(record["release"], expected_head=audit["policy_id"])
    review = _checked(record["evaluation"], active["evidence_id"])
    if (
        review.summary["scope"] != "callable"
        or review.summary["status"] != "passed"
        or review.model != active["active"]
        or review.model != audit["model_id"]
        or review.contract != active["contract_id"]
    ):
        raise ValueError("Decisions do not match this reviewed release.")
    reference = audit["reference_id"]
    if reference is not None:
        _pin(reference)
        if reference in active["withdrawn"]:
            raise ValueError("Reference withdrawn from this release.")
    calls = audit["reference_calls"]
    reasons = audit["reasons"]
    allowance = record["budget"]
    if allowance is None:
        if calls or "budget_exhausted" in reasons:
            raise ValueError("No recorded reference allowance.")
    elif (
        type(allowance) is not dict
        or set(allowance) != {"limit", "used"}
        or any(type(n) is not int or n < 0 for n in allowance.values())
        or allowance["used"] != calls
        or calls > allowance["limit"]
        or "authorization_required" in reasons
        or ("budget_exhausted" in reasons and calls < allowance["limit"])
    ):
        raise ValueError("Use one dedicated reference budget for this run.")
    count = audit["counts"]
    checks = audit["direct_checks"]
    return {
        "schema": "agentfem.field-run-summary.v1",
        "run_id": expected,
        "model_id": review.model,
        "reference_id": reference,
        "release_head": active["head"],
        "planned": audit["planned"],
        "counts": count,
        "missing": len(audit["missing"]),
        "unresolved": audit["planned"] - count["direct"] - count["reference"],
        "direct_fraction": audit["direct_fraction"],
        "reference_calls": calls,
        "call_limit": allowance["limit"] if allowance is not None else None,
        "direct_checks": {
            "resolved": checks["resolved"],
            "misses": len(checks["misses"]),
            "inconclusive": checks["inconclusive"],
            "unreviewed": checks["unreviewed"],
        },
        "evaluation": review.summary,
        **(
            {"iid_miss_limits": audit["iid_miss_limits"]}
            if iid_confidence is not None
            else {}
        ),
    }


def field_run_summary(record, *, expected_run, iid_confidence=None):
    """Recount a pinned historical field run, not the current live channel.

    Check the result seal separately. This checks the recorded decision
    ledger against its release and evaluation, not the numerical fields,
    wall time, external invoices or permission to run another job.
    iid_confidence is an optional analysis of the pinned evidence, subject
    to the same sampling assumptions as audit_field_decisions.
    """
    try:
        return _summary(_snapshot(record), expected_run, iid_confidence)
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError("Malformed field run.") from exc
