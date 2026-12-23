import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from agentfem import learning as af


def problem(fn, name):
    contract = af.FieldSignature(
        layout="fixed-bar-tip-v1",
        inputs=(af.FieldEncoding("force", "input", "N", shape=()),),
        outputs=(af.FieldEncoding("tip", "output", "m", shape=()),),
    )
    return contract.bind(fn, revision=name, signature=contract)


def solve(request):
    return {"tip": request["force"] * 1e-6}


def route(
    force, *, model=solve, reference=solve, check=True, verified=True, budget=None
):
    return af.route_fields(
        {"force": np.atleast_1d(force)},
        model=problem(model, "linear"),
        reference=problem(reference, "solid"),
        policy_id="bar-1",
        domain=lambda q: q["force"][0] <= 1000,
        check=lambda q, y: check,
        reference_check=lambda q, y: verified,
        budget=budget,
    )


def test_no_inferred_permission_or_fallback_credit():
    never = lambda q: pytest.fail("Unexpected solve")
    first = route(100, reference=never)
    assert first.status == "direct" and not first.reference_calls
    assert first.prediction.source == first.model_id
    outside = route(2000, model=never, reference=never)
    assert outside.status == "deferred" and outside.reason == "authorization_required"
    assert outside.prediction is None
    budget = af.SolveBudget(1)
    checked = route(100, check=False, budget=budget)
    assert checked.request_id == first.request_id != outside.request_id
    assert checked.status == "reference" and checked.reason == "prediction_check_failed"
    assert checked.prediction.source == "high_fidelity_fallback"
    assert checked.reference_calls == 1 and budget.remaining == 0
    assert (
        json.loads(json.dumps(checked.summary()))["source"] == "high_fidelity_fallback"
    )
    exhausted = route(100, check=False, budget=budget, reference=never)
    assert exhausted.reason == "budget_exhausted" and exhausted.prediction is None


def test_one_case_per_reservation():
    with pytest.raises(ValueError):
        route([1, 2], budget=af.SolveBudget(1))
    with pytest.raises(TypeError):
        route(2, budget=1)
    with pytest.raises(ValueError):
        af.SolveBudget(True)


def test_concurrent_calls_never_exceed_budget():
    budget = af.SolveBudget(3)
    with ThreadPoolExecutor(max_workers=5) as executor:
        rows = list(executor.map(lambda i: route(2000 + i, budget=budget), range(20)))
    assert sum(r.status == "reference" for r in rows) == 3
    assert sum(r.status == "deferred" for r in rows) == 17
    assert sum(r.reference_calls for r in rows) == 3
    assert len({r.request_id for r in rows}) == 20


def test_reference_failure_and_inconclusive_have_no_answer():
    def crash(q):
        raise RuntimeError("private detail")

    budget = af.SolveBudget(2)
    failed = route(2000, budget=budget, reference=crash)
    assert failed.reason == "reference_exception" and failed.prediction is None
    assert failed.error_type == "RuntimeError"
    assert "private" not in json.dumps(failed.summary())
    unknown = route(2000, budget=budget, verified=False)
    assert unknown.reason == "reference_inconclusive" and unknown.prediction is None
    assert budget.remaining == 0


def test_invalid_model_is_not_a_domain_miss():
    budget = af.SolveBudget(2)
    for fn in (
        lambda q: {"tip": [np.nan]},
        lambda q: {"tip": [np.inf]},
        lambda q: 1 / 0,
    ):
        decision = route(42, model=fn, budget=budget)
        assert decision.status == "failed" and decision.reason == "prediction_exception"
        assert not decision.reference_calls and decision.prediction is None
    assert route(42, check="no", budget=budget).reason == "prediction_check_exception"
    assert budget.remaining == 2


def test_cohort_counts_attempts_missing_rows_and_inconclusive_reviews():
    budget = af.SolveBudget(3)
    rows = [
        route(100),
        route(200),
        route(300),
        route(1001, budget=budget),
        route(1002, budget=budget, verified=False),
        route(1003, budget=budget, reference=lambda q: 1 / 0),
        route(1004, budget=budget),
    ]
    ids = [r.request_id for r in rows]
    audit = af.audit_field_decisions(
        rows[:-1], expected_requests=ids, direct_checks={ids[2]: None, ids[1]: False}
    )
    assert audit["counts"] == dict(direct=3, reference=1, deferred=1, failed=1)
    assert audit["reference_calls"] == 3 and budget.remaining == 0
    assert audit["missing"] == ids[-1:] and not audit["complete"]
    assert audit["direct_fraction"] == 3 / 7
    assert audit["answered_fraction"] == 4 / 7
    assert audit["direct_checks"] == {
        "resolved": 1,
        "inconclusive": 1,
        "unreviewed": 1,
        "misses": [ids[1]],
        "miss_fraction_among_resolved": 1.0,
        "miss_fraction_among_all_requests": None,
    }
    checks = {ids[0]: True, ids[1]: False, ids[2]: True}
    full = af.audit_field_decisions(rows, expected_requests=ids, direct_checks=checks)
    assert full["complete"] and full["counts"]["deferred"] == 2
    assert full["direct_checks"]["miss_fraction_among_resolved"] == 1 / 3
    assert full["direct_checks"]["miss_fraction_among_all_requests"] == 1 / 7
    assert full["cohort_id"] == audit["cohort_id"]
    assert full["evidence_id"] != audit["evidence_id"]
    records = json.loads(json.dumps([r.summary() for r in rows]))
    assert (
        af.audit_field_decisions(
            reversed(records), expected_requests=ids, direct_checks=checks
        )
        == full
    )


def test_no_fake_zero_risk_from_reference_only_or_no_audit():
    for answer in (route(10), route(1001), route(1002, budget=af.SolveBudget(1))):
        report = af.audit_field_decisions(
            [answer], expected_requests=[answer.request_id]
        )
        assert report["direct_checks"]["miss_fraction_among_resolved"] is None
        assert report["direct_checks"]["miss_fraction_among_all_requests"] is None


def test_no_cohort_mixing_or_credit_for_fallback():
    first, second = route(10).summary(), route(1001, budget=af.SolveBudget(1)).summary()
    ids = [r["request_id"] for r in (first, second)]
    for changes in [
        {"model_id": "different"},
        {"policy_id": "different"},
        {"reference_id": "different"},
        {"reference_id": None},
        {"reference_calls": 0},
        {"elapsed_seconds": float("nan")},
        {"source": "forged"},
        {"status": "direct"},
    ]:
        with pytest.raises(ValueError):
            af.audit_field_decisions(
                [first, {**second, **changes}], expected_requests=ids
            )
    for planned in [[], ids[:1], ids + ids]:
        with pytest.raises(ValueError):
            af.audit_field_decisions([first, second], expected_requests=planned)
    with pytest.raises(ValueError):
        af.audit_field_decisions([first, first], expected_requests=ids)
    with pytest.raises(ValueError):
        af.audit_field_decisions(
            [first, second], expected_requests=ids, direct_checks={ids[1]: True}
        )
    with pytest.raises(TypeError):
        af.audit_field_decisions(
            [first, second], expected_requests=ids, direct_checks={ids[0]: 1}
        )


def test_no_risk_inference_by_default_and_two_frozen_denominators():
    rows = [route(12), route(13), route(14), route(1500)]
    ids = [r.request_id for r in rows]
    options = dict(expected_requests=ids, direct_checks=dict.fromkeys(ids[:3], True))
    normal = af.audit_field_decisions(rows, **options)
    assert "iid_miss_limits" not in normal
    extended = af.audit_field_decisions(rows, iid_confidence=0.95, **options)
    bounds = extended.pop("iid_miss_limits")
    assert normal == extended
    assert bounds["method"] == "clopper_pearson_upper_bonferroni"
    assert bounds["joint_confidence"] == 0.95
    assert bounds["status"] == "computed"
    assert bounds["misses"] == 0 and bounds["evidence_id"] == normal["evidence_id"]
    for name, n in (("among_direct", 3), ("among_planned", 4)):
        assert bounds[name]["trials"] == n
        assert bounds[name]["upper"] == pytest.approx(1 - 0.025 ** (1 / n))
    assert json.loads(json.dumps(bounds, allow_nan=False)) == bounds


@pytest.mark.parametrize("bad", [True, 1, -1, 0, 1.1, 1e-30, np.nan, np.inf, "95%"])
def test_reject_ambiguous_iid_confidence(bad):
    row = route(80)
    with pytest.raises((ValueError, TypeError), match="confidence"):
        af.audit_field_decisions(
            [row], expected_requests=[row.request_id], iid_confidence=bad
        )


@pytest.mark.parametrize(
    "reason", ["missing", "unreviewed", "inconclusive", "failed", "no_direct"]
)
def test_no_bounds_on_partial_or_selective_checks(reason):
    first = route(12)
    second = route(2000)
    rows = [first, second]
    if reason == "failed":
        rows[1] = route(2000, budget=af.SolveBudget(1), reference=lambda _: 1 / 0)
    if reason == "no_direct":
        rows = [second]
    ids = [r.request_id for r in rows]
    if reason == "missing":
        ids.append("absent")
    checks = (
        {}
        if reason in ("unreviewed", "no_direct")
        else {ids[0]: None if reason == "inconclusive" else True}
    )
    bounds = af.audit_field_decisions(
        rows, expected_requests=ids, direct_checks=checks, iid_confidence=0.95
    )["iid_miss_limits"]
    assert bounds["status"] == "unavailable" and reason in bounds["reasons"]
    assert "among_direct" not in bounds and "among_planned" not in bounds


@pytest.mark.parametrize(
    "n,misses", [(1, 1), (9, 2), (9, 8), (34, 15), (367, 0), (368, 0)]
)
def test_one_sided_simultaneous_limits_against_binomial_inversion(n, misses):
    import math

    row = route(100).summary()
    ids = [f"trial-{k}" for k in range(n)]
    rows = [{**row, "request_id": key} for key in ids]
    checks = {k: i >= misses for i, k in enumerate(ids)}
    bounds = af.audit_field_decisions(
        rows, expected_requests=ids, direct_checks=checks, iid_confidence=0.95
    )["iid_miss_limits"]
    p = bounds["among_direct"]["upper"]
    assert bounds["misses"] == misses
    assert p == bounds["among_planned"]["upper"]
    if misses == n:
        assert p == 1.0
    else:
        assert sum(
            math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(misses + 1)
        ) == pytest.approx(0.025, abs=2e-13)
    if misses == 0:
        assert (p < 0.01) == (n >= 368)
