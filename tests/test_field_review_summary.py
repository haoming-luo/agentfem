# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The minimal report never grants permission or forwards project identifiers."""

from copy import deepcopy
import json

import numpy as np
import pytest

from agentfem import learning, provenance

SECRET = "/private/研发/client-a"
PIN = provenance.content_fingerprint


def review(*, table=True, mixed=False, fail=0.0, frozen=False, pinned=True):
    spec = learning.FieldSignature(
        inputs=(learning.FieldEncoding("x", "input", "K", shape=()),),
        outputs=(learning.FieldEncoding(SECRET, "output", "K", shape=(2,)),),
        layout=SECRET,
        output_bounds={SECRET: (0, None)},
    )
    groups = dict(
        training=(1,), validation=(2, 3), calibration=(4, 5, 6, 7), test=(8, 8, 9)
    )
    ids = {k: tuple(f"{SECRET}:{i}" for i in part) for k, part in groups.items()}
    batches = {
        k: {"x": np.array(part) + np.arange(len(part)) / 100}
        for k, part in groups.items()
    }

    def true(q):
        return {SECRET: np.column_stack([q["x"], q["x"]])}

    def answer(q):
        y = true(q)[SECRET]
        y += np.where(q["x"][:, None] == 8.01, fail, 0.0)
        return {SECRET: y}

    def model(fn, rev, submitted):
        m = spec.bind(fn, signature=spec, revision=SECRET + rev)
        if not submitted:
            return m
        data = m.submit(
            {
                "x": np.concatenate(
                    [v["x"] for k, v in batches.items() if k != "training"]
                )
            }
        )
        return spec.bind_submission(data, expected_fingerprint=data.fingerprint)

    def reference(group):
        return ids[group], batches[group], true(batches[group])

    models = {SECRET: model(answer, "winner", table)}
    if mixed:
        other = lambda q: {SECRET: true(q)[SECRET] * 1.001}
        models["runner-up"] = model(other, "second", not table)
    args = dict(
        models=models,
        training_ids=ids["training"],
        validation=reference("validation"),
        calibration_ids=ids["calibration"],
        test_ids=ids["test"],
        partition_inputs=batches if pinned else None,
        limits={SECRET: {"worst_l2": 0.02}},
        objective=(SECRET, "worst_l2"),
        coverage=0.8,
        load_calibration=lambda _: reference("calibration"),
    )
    plan = learning.evaluate_fields(**args)
    if frozen:
        return plan
    return learning.evaluate_fields(
        **args, load_test=lambda _: reference("test"), expected_plan=plan["plan_id"]
    )


def summarize(report):
    return learning.field_review_summary(
        report, expected_evaluation=report.get("evaluation_id")
    )


@pytest.mark.parametrize("table", [True, False])
@pytest.mark.parametrize("mixed", [True, False])
def test_scoped_allowlist_counts_groups_not_rows(table, mixed):
    report = review(table=table, mixed=mixed)
    before = deepcopy(report)
    summary = summarize(report)
    assert summary == {
        "schema": "agentfem.field-review-summary.v1",
        "scope": "submitted_answers_only" if table else "callable",
        "status": "passed",
        "validation_groups": 2,
        "calibration_groups": 4,
        "test_groups": 2,
        "outside_limits": 0,
        "outside_bound": 0,
        "target_coverage": 0.8,
        "observed_coverage": 1.0,
        "worst_error_to_limit": 0.0,
    }
    assert report == before
    assert "private" not in json.dumps(summary) and "sha256" not in json.dumps(summary)
    summary["scope"] = "modified"
    assert summarize(report)["scope"] != "modified"


@pytest.mark.parametrize("failure,hard", [(0.01, 0), (3.0, 1)])
def test_failed_test_is_still_reportable_but_never_deployable(tmp_path, failure, hard):
    report = review(table=False, fail=failure)
    summary = summarize(report)
    assert summary["status"] == report["status"] == "test_failed"
    assert summary["outside_limits"] == hard
    assert summary["outside_bound"] == 1 and summary["observed_coverage"] == 0.5
    assert (summary["worst_error_to_limit"] > 1.0) is bool(hard)
    channel = learning.ModelReleases.create(
        tmp_path / "m", project="x", policy_id="fixed"
    )
    for candidate in (report, summary):
        with pytest.raises(ValueError):
            channel.activate_fields(
                candidate, expected_evaluation=report["evaluation_id"]
            )


def test_report_requires_a_complete_test_and_separate_pin():
    with pytest.raises(ValueError):
        summarize(review(frozen=True))
    with pytest.raises(ValueError):
        summarize(review(pinned=False, table=False))
    report = review()
    with pytest.raises(ValueError):
        learning.field_review_summary(report, expected_evaluation="wrong")
    report["accepted"] = 1
    with pytest.raises(ValueError):
        summarize(report)


def repin(report):
    # Simulate a buggy producer with valid local fingerprints. Do not permit
    # invented counts or a forged result even if the summary hash is current.
    r = deepcopy(report)
    selection = r["selection"]
    omit = {
        "held_out",
        "held_out_loaded",
        "validation_only",
        "accepted",
        "selection_id",
    }
    selection["selection_id"] = PIN(
        {k: v for k, v in selection.items() if k not in omit}
    )
    c = r["calibration"]
    c.pop("calibration_id")
    c["calibration_id"] = PIN(c)
    r.pop("evaluation_id")
    r.pop("plan_id")
    stage = {k: v for k, v in r.items() if k != "status"}
    r["plan_id"] = PIN({**stage, "accepted": False, "test": None})
    r["evaluation_id"] = PIN(r)
    return r


@pytest.mark.parametrize(
    "path,value",
    [
        (("status",), "passed"),
        (("accepted",), 0),
        (("accepted",), True),
        (("test", "observed_coverage"), True),
        (("test", "observed_coverage"), "0.5"),
        (("test", "outside_bound"), [SECRET + ":8", SECRET + ":8"]),
        (("test", "outside_limits"), []),
        (("test", "drivers", SECRET + ":8", "ratio"), 0.0),
        (("test", "drivers", SECRET + ":8", "limit"), True),
        (("test", "drivers", SECRET + ":8", "case_index"), 2),
        (("test", "scores", SECRET + ":8"), True),
        (("calibration", "rank"), 4.0),
        (("calibration", "group_count"), 5),
        (("calibration", "bound"), False),
        (("calibration", "method"), "iid_tolerance_group_max_ratio"),
        (("calibration", "development_ids"), ["duplicate"]),
        (("selection", "held_out_loaded"), True),
        (("selection", "validation", SECRET, "metrics", SECRET, "worst_l2"), False),
        (("selection", "validation", "runner-up", "metrics", SECRET, "worst_l2"), -2.0),
        (("selection", "validation", SECRET, "metrics", SECRET, "worst_l2"), 0.01),
        (("conformance", "runner-up", "compatible"), False),
        (("conformance", "runner-up", "rtol"), 1e-2),
        (("conformance", "runner-up", "rtol"), "1e-7"),
        (("conformance", "runner-up", "atol"), 1e-6),
        (("conformance", "runner-up", "atol"), False),
        (("submissions", SECRET, "author_revision"), "changed"),
        (("submissions", SECRET, "scope"), "callable"),
        (("submissions", SECRET, "dataset"), "a" * 64),
        (("partition_inputs", "test"), ""),
    ],
)
def test_contradiction_even_with_matching_pin(path, value):
    report = review(fail=1.0, mixed=True)
    original = repin(report)
    assert report == original and summarize(report)["status"] == "test_failed"
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        summarize(repin(report))


def test_unknown_extra_data_cannot_expand_export():
    report = review()
    sanitized = summarize(report)
    report["private"] = {"password": SECRET}
    report["test"]["note"] = SECRET
    report["test"]["drivers"][SECRET + ":8"]["extra"] = SECRET
    assert summarize(repin(report)) == sanitized


def test_pinned_snapshot_does_not_follow_rewritten_manifest_or_unpinned_inventory(
    tmp_path, monkeypatch
):
    path = tmp_path / "result.json"
    record = {
        "schema": "agentfem.simulation-result",
        "artifacts": {},
        "metadata": {"field_evaluation": review()},
    }
    record["provenance_seal"] = provenance.seal_manifest(
        record, base=tmp_path, producer_version="test"
    )
    text = json.dumps(record)
    path.write_text(text, encoding="utf-8")
    pin = record["provenance_seal"]["seal_id"]
    original = provenance._artifact_inventory

    def inventory(*args, **kwargs):
        path.write_text("{}", encoding="utf-8")
        return original(*args, **kwargs)

    monkeypatch.setattr(provenance, "_artifact_inventory", inventory)
    checked = provenance.read_verified_manifest(path, expected_seal=pin)
    assert checked == json.loads(text)
    assert path.read_text() == "{}"
    monkeypatch.setattr(
        provenance, "_artifact_inventory", lambda *_a, **_k: pytest.fail("not pinned")
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        provenance.read_verified_manifest(path, expected_seal=pin + "x")
    path.write_text('{"schema": "wrong",' + text[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        provenance.read_verified_manifest(path, expected_seal=pin)
    record["artifacts"]["unknown"] = "unknown.bin"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        provenance.read_verified_manifest(path, expected_seal=pin)
