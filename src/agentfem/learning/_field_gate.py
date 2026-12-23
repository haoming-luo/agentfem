# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a pinned confirmation once; disclosure and release are distinct uses."""

from dataclasses import dataclass
import json
import math
import re

from ..provenance import content_fingerprint
from .calibration import _criteria, _group_ids
from .fields import FieldSignature, _conforms, _model_id, _name
from .selection import _winner, _within


@dataclass(frozen=True)
class _Confirmation:
    model: str
    contract: str
    evaluation: str
    summary: dict


def _require(condition):
    if not condition:
        raise ValueError("Inconsistent or incomplete field confirmation.")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _pin(value):
    _require(re.fullmatch(r"sha256:[0-9a-f]{64}", value))


def _scores(values, ids, drivers, limits, regions):
    _require(set(values) == set(drivers) == set(ids))
    for key, ratio in values.items():
        trigger = drivers[key]
        i = trigger["case_index"]
        _require(type(i) is int and 0 <= i < len(ids) and ids[i] == key)
        where = trigger["region"]
        bounds = limits if where == "all" else regions[where]
        limit = bounds[trigger["field"]][trigger["metric"]]
        error = trigger["error"]
        _require(
            _number(error)
            and _number(ratio)
            and _number(trigger["limit"])
            and _number(trigger["ratio"])
            and ratio == trigger["ratio"]
            and limit == trigger["limit"]
            and ratio == error / limit
        )


def _candidates(record, signature):
    """Report only the scope of the winner, including in mixed reviews."""
    models = record["models"]
    _require(len(set(models.values())) == len(models))
    submissions = record.get("submissions", {})
    _require(isinstance(submissions, dict) and set(submissions) <= set(models))
    for name, item in submissions.items():
        dataset = item["dataset"]
        _require(
            item["scope"] == "submitted_answers_only"
            and ("source" not in item or item["source"] == "sampled_fields")
            and re.fullmatch(r"[0-9a-f]{64}", dataset)
            and _model_id(signature, item["author_revision"]) == item["author_model_id"]
            and _model_id(signature, "replay:" + dataset) == models[name]
        )
    checks = record["conformance"]
    _require(set(checks) == set(models))
    outputs = {f.name for f in signature.outputs}
    for name, model in models.items():
        _name(name, "candidate")
        _pin(model)
        row = checks[name]
        _pin(row["request_id"])
        _require(
            _conforms(
                row,
                model_id=model,
                count=len(record["partitions"]["validation"]),
                outputs=outputs,
            )
        )
    _require(len({row["request_id"] for row in checks.values()}) == 1)
    selected = record["selection"]["selected"]
    return "submitted_answers_only" if selected in submissions else "callable"


def _valid_metrics(metrics, limits):
    _require(set(metrics) == set(limits))
    for key, criteria in limits.items():
        _require(all(_number(metrics[key][criterion]) for criterion in criteria))
    return _within(metrics, limits)


def _check_selection(selection, limits, regions):
    _require(
        selection["validation_only"] is True
        and selection["held_out_loaded"] is False
        and selection["held_out"] is None
        and selection["accepted"] is False
    )
    _pin(selection["validation_id"])
    reports = selection["validation"]
    _require(set(reports) == set(selection["candidate_ids"]))
    for row in reports.values():
        passed = _valid_metrics(row["metrics"], limits)
        regional = row.get("regions", {})
        _require(set(regional) == set(regions))
        for key, criteria in regions.items():
            passed &= _valid_metrics(regional[key], criteria)
        _require(row["passed"] is passed)
    field, metric = objective = selection["objective"]
    names = selection.get("objective_regions", [])
    _require(isinstance(objective, list) and metric in limits[field])
    _require(
        isinstance(names, list) and all(metric in regions[r][field] for r in names)
    )
    _require(selection["selected"] == _winner(reports, objective, names))


def _test_summary(test, ids, limits, regions, bound, coverage):
    _pin(test["input_id"])
    scores = test["scores"]
    _scores(scores, ids, test["drivers"], limits, regions)
    outside = {k for k, score in scores.items() if score > bound}
    failed = {k for k, score in scores.items() if score > 1}
    for key, expected in (("outside_bound", outside), ("outside_limits", failed)):
        values = test[key]
        _require(
            isinstance(values, list)
            and len(values) == len(expected)
            and set(values) == expected
        )
    observed = (len(scores) - len(outside)) / len(scores)
    _require(
        _number(test["observed_coverage"]) and observed == test["observed_coverage"]
    )
    passed = not failed and observed >= coverage
    return {
        "status": "passed" if passed else "test_failed",
        "test_groups": len(scores),
        "outside_limits": len(failed),
        "outside_bound": len(outside),
        "target_coverage": float(coverage),
        "observed_coverage": observed,
        "worst_error_to_limit": float(max(scores.values())),
    }


def _receipt(record, expected):
    evaluation = record.pop("evaluation_id")
    _require(
        type(expected) is str and evaluation == expected == content_fingerprint(record)
    )
    _require(record["schema"] == "agentfem.field-evaluation.v1")
    status = record.pop("status")
    test = record["test"]
    plan = record.pop("plan_id")
    _require(plan == content_fingerprint({**record, "test": None, "accepted": False}))

    signature = FieldSignature.from_summary(record["signature"])
    parts = record["partitions"]
    _require(
        set(parts)
        == set(record["partition_inputs"])
        == {"training", "validation", "calibration", "test"}
    )
    used = set()
    for stage, group in parts.items():
        ids = _group_ids(group)
        _require(isinstance(group, list) and not used.intersection(ids))
        _pin(record["partition_inputs"][stage])
        used.update(ids)
    selection = record["selection"]
    identity = {
        k: v
        for k, v in selection.items()
        if k
        not in {
            "held_out",
            "held_out_loaded",
            "validation_only",
            "accepted",
            "selection_id",
        }
    }
    _require(selection["selection_id"] == content_fingerprint(identity))
    name = selection["selected"]
    model = record["models"][name]
    scope = _candidates(record, signature)
    _require(selection["candidate_ids"] == record["models"])
    _require(
        selection["partitions"]
        == {
            "training": parts["training"],
            "validation": parts["validation"],
            "held_out": parts["test"],
        }
    )
    c = record["calibration"]
    calibration = c.pop("calibration_id")
    _require(calibration == content_fingerprint(c) and c["held_out"] is None)
    _require(c["model_id"] == model and c["within_limits"] is True)
    _require(set(selection["limits"]) == {f.name for f in signature.outputs})
    regions = selection.get("region_limits", {})
    coverage = record["coverage"]
    limits, regions, n, rank, tolerance = _criteria(
        parts["calibration"],
        selection["limits"],
        coverage,
        record["confidence"],
        regions,
    )
    _check_selection(selection, limits, regions)
    _pin(c["calibration_input_id"])
    method = (
        "iid_tolerance_group_max_ratio"
        if tolerance
        else "split_conformal_group_max_ratio"
    )
    _require(c["method"] == method)
    _require(content_fingerprint(c["limits"]) == content_fingerprint(limits))
    _require(content_fingerprint(c["region_limits"]) == content_fingerprint(regions))
    _require(c["coverage"] == coverage and c.get("confidence") == record["confidence"])
    _require(type(c["rank"]) is int and type(c["group_count"]) is int)
    _require(c["rank"] == rank and c["group_count"] == n)
    _require(all(c[key] == value for key, value in tolerance.items()))
    _require(
        c["development_ids"] == sorted(set(parts["training"] + parts["validation"]))
    )
    _scores(
        c["calibration_scores"],
        parts["calibration"],
        c["calibration_drivers"],
        limits,
        regions,
    )
    bound = sorted(c["calibration_scores"].values())[rank - 1]
    _require(_number(c["bound"]) and 0 <= bound <= 1 and c["bound"] == bound)
    outcome = _test_summary(test, parts["test"], limits, regions, bound, coverage)
    _require(status == outcome["status"] and record["accepted"] is (status == "passed"))

    # New confirmation groups are expected for a replacement. The physical
    # signature, quality limits and model-selection objective stay fixed.
    contract = content_fingerprint(
        {
            "kind": "field",
            "signature": signature.fingerprint,
            "limits": limits,
            "regions": regions,
            "coverage": coverage,
            "confidence": record["confidence"],
            "objective": selection["objective"],
            "objective_regions": selection.get("objective_regions", []),
            "group_counts": {
                label: len(set(parts[label]))
                for label in ("validation", "calibration", "test")
            },
        }
    )
    # No hashes, names, IDs, user text or unreviewed dictionary fragments.
    summary = {
        "schema": "agentfem.field-review-summary.v1",
        "scope": scope,
        "validation_groups": len(set(parts["validation"])),
        "calibration_groups": n,
        **outcome,
    }
    return _Confirmation(model, contract, evaluation, summary)


def _checked(report, expected):
    try:
        return _receipt(json.loads(json.dumps(report, allow_nan=False)), expected)
    except (KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
        raise ValueError("Malformed field confirmation.") from exc


def field_receipt(report, *, expected):
    """Deployment still requires a successful review of a live callable."""
    receipt = _checked(report, expected)
    _require(receipt.summary["status"] == "passed")
    if receipt.summary["scope"] != "callable":
        raise ValueError("Submitted answers are not a deployable model.")
    return receipt.model, receipt.contract, receipt.evaluation


def field_review_summary(report, *, expected_evaluation):
    """Summarize a completed, reviewer-pinned test without names or arrays.

    Includes unsuccessful tests. Unconfirmed plans and missing input pins
    are errors, not empty tests. No model code, test labels or file access
    required. Review aggregates before sharing; they are not anonymized.
    A summary cannot authorize deployment or substitute for local evidence.
    """
    return _checked(report, expected_evaluation).summary
