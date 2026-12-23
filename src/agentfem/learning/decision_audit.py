# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Count routed answers and independent spot checks, without evaluating a model."""

from collections import Counter
from collections.abc import Mapping
import math
from numbers import Real

from ..provenance import content_fingerprint
from .fields import _name
from .routing import FieldDecision


def _decision(value):
    record = value.summary() if isinstance(value, FieldDecision) else value
    if (
        not isinstance(record, Mapping)
        or record.get("schema") != "agentfem.field-decision.v1"
        or not {
            "reference_id",
            "source",
            "status",
            "reference_calls",
            "elapsed_seconds",
            "error_type",
        }.issubset(record)
    ):
        raise ValueError("Expected a field decision or its summary.")
    for key in ("model_id", "request_id", "policy_id", "reason"):
        _name(record.get(key), key)
    ref = record["reference_id"]
    if ref is not None:
        _name(ref, "reference_id")
        if ref == record["model_id"]:
            raise ValueError("Reference and model identities must differ.")
    status, calls = record["status"], record["reference_calls"]
    seconds = record["elapsed_seconds"]
    if (
        type(seconds) not in (float, int)
        or not math.isfinite(seconds)
        or seconds < 0
        or type(calls) is not int
        or calls not in (0, 1)
        or (calls and ref is None)
    ):
        raise ValueError("Invalid cost counters.")
    error = record["error_type"]
    source = record["source"]
    if status == "direct":
        valid = (
            source == record["model_id"]
            and not calls
            and record["reason"] == "checks_passed"
            and error is None
        )
    elif status == "reference":
        valid = (
            source == "high_fidelity_fallback"
            and calls == 1
            and error is None
            and record["reason"]
            in ("prediction_check_failed", "outside_applicability_domain")
        )
    elif status == "deferred":
        reasons = {
            "reference_unavailable",
            "authorization_required",
            "budget_exhausted",
            "reference_inconclusive",
        }
        valid = (
            source is None
            and error is None
            and record["reason"] in reasons
            and calls == int(record["reason"] == "reference_inconclusive")
            and (ref is None) == (record["reason"] == "reference_unavailable")
        )
    elif status == "failed":
        errors = (
            "domain_exception",
            "prediction_exception",
            "prediction_check_exception",
            "reference_exception",
            "reference_check_exception",
        )
        valid = (
            source is None
            and isinstance(error, str)
            and bool(error.strip())
            and (
                record["reason"] == "release_changed"
                or (
                    record["reason"] in errors
                    and calls == int(record["reason"].startswith("reference"))
                )
            )
        )
    else:
        valid = False
    if not valid:
        raise ValueError("Inconsistent field decision status, source or reservation.")
    return record


def _upper(misses, trials, alpha):
    # Invert P_p(X <= misses) = alpha. Evaluate the small tail directly.
    if misses == trials:
        return 1.0
    if misses == 0:
        return -math.expm1(math.log(alpha) / trials)
    from scipy.special import betainccinv

    upper = float(betainccinv(misses + 1, trials - misses, alpha))
    if not 0.0 < upper <= 1.0:
        raise ArithmeticError("Invalid binomial upper limit.")
    return upper


def _miss_limits(audit, confidence):
    if (
        not isinstance(confidence, Real)
        or isinstance(confidence, bool)
        or not 0 < confidence < 1
        or not 0 < 1 - float(confidence) < 1
    ):
        raise ValueError("Use a representable IID confidence strictly between 0 and 1.")
    checks = audit["direct_checks"]
    counts = audit["counts"]
    issues = {
        "missing": not audit["complete"],
        "failed": counts["failed"],
        "no_direct": not counts["direct"],
        "inconclusive": checks["inconclusive"],
        "unreviewed": checks["unreviewed"],
    }
    reasons = [name for name, present in issues.items() if present]
    record = {
        "evidence_id": audit["evidence_id"],
        "method": "clopper_pearson_upper_bonferroni",
        "joint_confidence": float(confidence),
    }
    if reasons:
        return {**record, "status": "unavailable", "reasons": reasons}

    # Two fixed estimands. Bonferroni does not assume they are independent.
    alpha = (1 - float(confidence)) / 2
    misses = len(checks["misses"])

    def limit(trials):
        return {"trials": trials, "upper": _upper(misses, trials, alpha)}

    return {
        **record,
        "status": "computed",
        "misses": misses,
        "among_direct": limit(counts["direct"]),
        "among_planned": limit(audit["planned"]),
    }


def audit_field_decisions(
    decisions,
    *,
    expected_requests,
    direct_checks=None,
    iid_confidence=None,
):
    """Summarize one frozen cohort with at most one decision per physical request.

    Supply the planned request IDs, not a list derived from successful outcomes.
    Optional independent checks map DIRECT request IDs to True (passed), False
    (miss) or None (reference inconclusive). Omitted means unreviewed. This
    does not solve, check signatures, authenticate records or infer correctness
    from the model's own acceptance rule. Paired physical comparisons belong
    to the project. Do not interpret reviewed-subset rates as population risk.

    Set iid_confidence only for a fixed policy on a prespecified fixed-size
    IID cohort, not adaptive, correlated or repeatedly inspected trials.
    Returns simultaneous one-sided binomial upper limits for a direct miss
    per direct answer and per planned request, or explicit missing evidence.
    The caller owns these assumptions. No default inference or admission.
    """
    if isinstance(expected_requests, str):
        raise TypeError("Provide a sequence of unique planned requests.")
    ids = tuple(_name(i, "request_id") for i in expected_requests)
    planned = set(ids)
    if not planned or len(planned) != len(ids):
        raise ValueError("Use nonempty unique planned requests.")
    checks = {} if direct_checks is None else direct_checks
    if not isinstance(checks, Mapping):
        raise TypeError("Use checks keyed by request ID.")
    checks = dict(checks)
    if any(v is not None and type(v) is not bool for v in checks.values()):
        raise TypeError("Each check must be True, False or None.")
    rows = {}
    identities = set()
    statuses = dict.fromkeys(("direct", "reference", "deferred", "failed"), 0)
    calls = 0
    reasons = Counter()
    for item in decisions:
        row = _decision(item)
        key = row["request_id"]
        if key not in planned or key in rows:
            raise ValueError("Unplanned or duplicate decision.")
        identities.add((row["model_id"], row["reference_id"], row["policy_id"]))
        status = row["status"]
        rows[key] = {
            k: row[k]
            for k in ("status", "source", "reason", "reference_calls", "error_type")
        }
        statuses[status] += 1
        calls += row["reference_calls"]
        reasons[row["reason"]] += 1
    if len(identities) != 1:
        raise ValueError(
            "Audit one nonempty frozen model, reference and policy at a time."
        )
    model, ref, policy = identities.pop()
    direct = {k for k, v in rows.items() if v["status"] == "direct"}
    if not direct.issuperset(checks):
        raise ValueError(
            "Only direct answers may receive independent predictor checks."
        )
    resolved = sum(v is not None for v in checks.values())
    wrong = [k for k in ids if checks.get(k) is False]
    missing = [k for k in ids if k not in rows]
    cohort = content_fingerprint(
        {"model": model, "reference": ref, "policy": policy, "requests": list(ids)}
    )
    audit = {
        "schema": "agentfem.field-decision-audit.v1",
        "cohort_id": cohort,
        "model_id": model,
        "reference_id": ref,
        "policy_id": policy,
        "planned": len(ids),
        "observed": len(rows),
        "missing": missing,
        "complete": not missing,
        "counts": statuses,
        "reasons": dict(reasons),
        "reference_calls": calls,
        "direct_fraction": len(direct) / len(ids),
        "answered_fraction": (len(direct) + statuses["reference"]) / len(ids),
        "direct_checks": {
            "resolved": resolved,
            "inconclusive": len(checks) - resolved,
            "unreviewed": len(direct) - len(checks),
            "misses": wrong,
            "miss_fraction_among_resolved": len(wrong) / resolved if resolved else None,
            "miss_fraction_among_all_requests": (
                len(wrong) / len(ids)
                if not missing and resolved == len(direct) and direct
                else None
            ),
        },
        "evidence_id": content_fingerprint(
            {"cohort": cohort, "outcomes": rows, "direct_checks": checks}
        ),
    }
    if iid_confidence is not None:
        audit["iid_miss_limits"] = _miss_limits(audit, iid_confidence)
    return audit
