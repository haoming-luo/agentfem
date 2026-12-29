"""Deployment is opt-in: scoring alone must not turn a replay into a model."""

from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

import numpy as np
import pytest

from agentfem import learning as af
from agentfem.provenance import content_fingerprint


def _examples(ids):
    x = np.asarray(ids, dtype=float)
    return ids, {"x": x}, {"y": np.stack([x, x], axis=1)}


def _model(version, *, layout="rod", fn=None):
    signature = af.FieldSignature(
        layout=layout,
        inputs=(af.FieldEncoding("x", "input", "N", shape=()),),
        outputs=(af.FieldEncoding("y", "output", "m", shape=(2,)),),
    )
    return signature.bind(
        fn or (lambda q: _examples(q["x"])[2]), revision=version, signature=signature
    )


def _review(model, *, pinned=True, limit=0.01, error=0.0, regions=None):
    parts = dict(
        training=("1",),
        validation=("2", "3"),
        calibration=("4", "5", "6", "7"),
        test=("8", "9"),
    )
    options = dict(
        models={"rod": model},
        training_ids=parts["training"],
        validation=_examples(parts["validation"]),
        calibration_ids=parts["calibration"],
        test_ids=parts["test"],
        coverage=0.8,
        limits={"y": {"worst_l2": limit}},
        objective=("y", "worst_l2"),
        load_calibration=_examples,
    )
    if pinned:
        options["partition_inputs"] = {k: _examples(v)[1] for k, v in parts.items()}
    if regions:
        options.update(
            regions=lambda q: {"end": np.array([False, True])},
            region_limits={"end": {"y": {"worst_linf": regions}}},
        )
    frozen = af.evaluate_fields(**options)

    def load(ids):
        group, q, y = _examples(ids)
        return group, q, {"y": y["y"] + error}

    return af.evaluate_fields(
        **options, load_test=load, expected_plan=frozen["plan_id"]
    )


def _start(tmp_path):
    return af.ModelReleases.create(
        tmp_path / "模型#1.sqlite", project="rod", policy_id="held:v1"
    )


def _activate(channel, report):
    return channel.activate_fields(report, expected_evaluation=report["evaluation_id"])


def _route(channel, model, *, guard=lambda *_: True):
    return channel.route({"x": [10.0]}, model=model, domain=lambda _: True, check=guard)


def test_upgrade_withdraw_and_restore_on_offline_archive(tmp_path):
    v1, v2 = _model("1"), _model("2")
    first, second = _review(v1), _review(v2)
    start = _start(tmp_path)
    with pytest.raises(PermissionError):
        _route(start, v1)
    with pytest.raises(FileExistsError):
        _start(tmp_path)
    a = _activate(start, first)
    one = _route(a, v1)
    assert one.status == "direct" and one.policy_id == a.head
    b = _activate(a, second)
    archive = json.loads(json.dumps(b.summary()))
    assert _route(b, v2).status == "direct"
    with pytest.raises(ValueError, match="STALE"):
        _route(a, v1)
    with pytest.raises(PermissionError):
        _route(b, v1)
    paused = b.withdraw(v2.model_id, reason="drift")
    assert paused.summary()["active"] is None
    with pytest.raises(PermissionError):
        _route(paused, v2)
    with pytest.raises(PermissionError):
        _route(paused, v1)
    c = _activate(paused, first)
    assert c.head != a.head and c.summary()["withdrawn"] == [v2.model_id]
    with pytest.raises(ValueError, match="withdrawn"):
        _activate(c, second)
    with pytest.raises(ValueError, match="STALE"):
        af.ModelReleases(c.path, b.head)
    reopened = af.ModelReleases(c.path, c.head)
    answer = _route(reopened, v1)
    assert answer.status == "direct" and answer.policy_id != one.policy_id
    assert answer.request_id == one.request_id and answer.model_id == one.model_id
    snapshot = reopened.summary()
    historical = af.ModelReleases.replay(
        snapshot, expected_head=c.head, decision=one.summary(), evaluation=first
    )
    assert historical["head"] == a.head
    assert historical["evidence_id"] == first["evaluation_id"]
    with pytest.raises(ValueError):
        af.ModelReleases.replay(
            snapshot, expected_head=c.head, decision=one, evaluation=second
        )
    with pytest.raises(ValueError, match="not active"):
        af.ModelReleases.replay(
            snapshot,
            expected_head=c.head,
            decision={**one.summary(), "policy_id": b.head},
        )
    with pytest.raises(ValueError, match="not found"):
        af.ModelReleases.replay(
            snapshot,
            expected_head=c.head,
            decision={**one.summary(), "policy_id": "another"},
        )
    assert af.ModelReleases.replay(archive, expected_head=b.head) == archive
    with pytest.raises(ValueError):
        af.ModelReleases.replay(archive, expected_head=c.head)
    archive["active"] = v1.model_id
    with pytest.raises(ValueError):
        af.ModelReleases.replay(archive, expected_head=b.head)


def test_no_automatic_rollback_or_reuse_of_withdrawn_revision(tmp_path):
    one, two = _model("1"), _model("2")
    a = _activate(_start(tmp_path), _review(one))
    b = _activate(a, _review(two))
    with pytest.raises(ValueError, match="withdrawal reason"):
        b.withdraw(one.model_id, reason=" ")
    c = b.withdraw(one.model_id, reason="replaced")
    assert _route(c, two).status == "direct"
    budget = af.SolveBudget(1)
    with pytest.raises(PermissionError, match="withdrawn reference"):
        c.route(
            {"x": [10.0]},
            model=two,
            domain=lambda _: False,
            check=lambda *_: True,
            reference=one,
            reference_check=lambda *_: True,
            budget=budget,
        )
    assert budget.remaining == 1
    with pytest.raises(ValueError, match="withdrawn"):
        _activate(c, _review(one))
    with pytest.raises(ValueError, match="Unknown"):
        c.withdraw(_model("3").model_id, reason="drift")
    with pytest.raises(ValueError, match="already active"):
        _activate(c, _review(two))


@pytest.mark.parametrize(
    "change",
    [
        "unconfirmed",
        "scope",
        "status",
        "identity",
        "bound",
        "failed",
        "test",
        "seal",
        "pin",
        "unchecked",
        "withdrawn",
        "changed_test",
    ],
)
def test_invalid_evidence_never_changes_active_version(tmp_path, change):
    active = _model("1")
    channel = _activate(_start(tmp_path), _review(active))
    other = _model("2")
    report = _review(
        other, pinned=change != "unchecked", error=10 if change == "failed" else 0
    )
    if change == "unconfirmed":
        report.pop("test")
    elif change == "scope":
        report["submissions"] = {"rod": {}}
    elif change == "status":
        report["accepted"] = 1
    elif change == "identity":
        report["models"]["rod"] = active.model_id
    elif change == "bound":
        report["calibration"]["bound"] = 1.1
    elif change == "test":
        report["test"]["scores"]["8"] = 1.2
    elif change == "seal":
        report["plan_id"] = "wrong"
    elif change == "withdrawn":
        report["test"]["outside_limits"] = ["9"]
    elif change == "changed_test":
        report["test"]["observed_coverage"] = 0.5
    report.pop("evaluation_id")
    pin = active.model_id if change == "pin" else content_fingerprint(report)
    report["evaluation_id"] = content_fingerprint(report)
    with pytest.raises(ValueError):
        channel.activate_fields(report, expected_evaluation=pin)
    assert _route(channel, active).status == "direct"


def test_same_signature_cannot_switch_criteria_or_regions(tmp_path):
    a = _activate(_start(tmp_path), _review(_model("1"), regions=0.01))
    for report in (
        _review(_model("2", layout="beam"), regions=0.01),
        _review(_model("2"), limit=0.02, regions=0.01),
        _review(_model("2"), regions=0.02),
    ):
        with pytest.raises(ValueError, match="criteria changed"):
            _activate(a, report)


def test_no_release_of_precomputed_answers(tmp_path):
    fn = _model("1")
    answers = fn.submit({"x": np.arange(2, 10, dtype=float)})
    replay = fn.signature.bind_submission(
        answers, expected_fingerprint=answers.fingerprint
    )
    report = _review(replay)
    assert report["accepted"]
    with pytest.raises(ValueError, match="Submitted answers"):
        _activate(_start(tmp_path), report)


def test_one_writer_wins_and_truncation_is_not_repaired(tmp_path):
    journal = _start(tmp_path)
    reports = [_review(_model("1")), _review(_model("2"))]

    def activate(report):
        try:
            return _activate(journal, report)
        except ValueError as exc:
            assert "STALE" in str(exc)

    with ThreadPoolExecutor(2) as writers:
        winners = list(filter(None, writers.map(activate, reports)))
    assert len(winners) == 1
    (current,) = winners
    with sqlite3.connect(current.path) as db:
        db.execute("DELETE FROM model_events WHERE ordinal = 1")
    db.close()
    with pytest.raises(ValueError, match="STALE"):
        current.summary()
    with pytest.raises(ValueError, match="STALE"):
        _activate(current, reports[1])


@pytest.mark.parametrize("reference", [True, False])
def test_changed_release_during_execution_discards_answer_but_counts_work(
    tmp_path, reference
):
    model = _model("1")
    channel = _activate(_start(tmp_path), _review(model))
    budget = af.SolveBudget(1)

    def revoke(*_):
        channel.withdraw(model.model_id, reason="drift")
        return True

    row = channel.route(
        {"x": [10.0]},
        model=model,
        budget=budget,
        domain=lambda _: not reference,
        check=revoke,
        reference=_model("truth"),
        reference_check=revoke,
    )
    assert row.status == "failed" and row.reason == "release_changed"
    assert row.prediction is None and budget.remaining == 1 - int(reference)
    assert af.audit_field_decisions([row], expected_requests=[row.request_id])[
        "reference_calls"
    ] == int(reference)


@pytest.fixture
def cohort(tmp_path):
    model = _model("1")
    report = _review(model)
    channel = _activate(_start(tmp_path), report)
    budget = af.SolveBudget(2)
    truth = _model("ref")

    def check(q, y):
        if q["x"][0] == 15:
            raise ArithmeticError("local detail")
        return True

    cases = [{"x": [float(i)]} for i in range(10, 18)]
    requests = [model.signature.request_id(q) for q in cases]
    decisions = [
        channel.route(
            q,
            model=model,
            budget=budget,
            reference=truth,
            reference_check=check,
            domain=lambda q: bool(q["x"][0] < 14),
            check=check,
        )
        for q in cases[:-1]
    ]
    return (
        channel,
        decisions,
        {
            "evaluation": report,
            "budget": budget,
            "expected_requests": requests,
            "direct_checks": dict(zip(requests[:3], (True, False, None))),
        },
    )


def _result(cohort):
    from agentfem.results import SimulationResult

    channel, decisions, options = cohort
    result = SimulationResult("batch")
    before = result.trust_level
    pin = channel.record_fields(result, decisions, **options)
    assert result.trust_level == before and result.verification is None
    return result, pin


def test_field_run_sealed_offline_review(cohort, tmp_path, capsys):
    from agentfem import cli
    from agentfem.provenance import read_verified_manifest

    result, pin = _result(cohort)
    channel, decisions, options = cohort
    with pytest.raises(ValueError, match="already"):
        channel.record_fields(result, decisions, **options)
    channel.withdraw(decisions[0].model_id, reason="drift")
    options["direct_checks"].clear()
    options["evaluation"].clear()
    path = result.write_manifest(tmp_path / "result.json")
    seal = json.loads(path.read_text())["provenance_seal"]["seal_id"]
    record = read_verified_manifest(path, expected_seal=seal)
    saved = record["metadata"]["field_run"]
    assert "local detail" not in json.dumps(saved)
    with pytest.raises(ValueError):
        af.field_run_summary(saved, expected_run=content_fingerprint("other"))
    summary = af.field_run_summary(saved, expected_run=pin)
    assert summary["unresolved"] == 3
    assert summary["planned"] == 8 and summary["missing"] == 1
    assert summary["counts"] == dict(direct=4, reference=1, failed=1, deferred=1)
    assert summary["direct_checks"] == dict(
        resolved=2, misses=1, inconclusive=1, unreviewed=1
    )
    assert summary["reference_calls"] == summary["call_limit"] == 2
    assert summary["evaluation"]["test_groups"] == 2
    assert "Reference calls: 2/2" in result.format()
    capsys.readouterr()
    for command, flag in (
        ("show", "--summary"),
        ("inspect", "--evidence"),
        ("verify", "--evidence"),
    ):
        assert cli.main([command, str(path), flag, "--json"]) == 0
        brief = json.loads(capsys.readouterr().out)
        assert brief["field_run"] == {"status": "recorded", **summary}
        assert "decisions" not in brief["field_run"]
    assert cli.main(["show", str(path)]) == 0
    output = capsys.readouterr().out
    assert "Recorded run: 4/8 direct" in output and "1/2 missed" in output


@pytest.mark.parametrize(
    "case",
    [
        "no_budget",
        "swapped",
        "uncharged",
        "foreign",
        "missing",
        "moved",
        "repeat",
        "checks",
        "label",
    ],
)
def test_field_run_refuses_incompatible_deposit(cohort, case):
    from agentfem.results import SimulationResult

    channel, rows, options = cohort
    result = SimulationResult("test")
    if case == "no_budget":
        options.pop("budget")
    elif case == "swapped":
        other = af.SolveBudget(2)
        other._reserve()
        other._reserve()
        options["budget"] = other
    elif case == "uncharged":
        rows.pop(4)
    elif case == "foreign":
        options["evaluation"] = _review(_model("2"))
    elif case == "missing":
        options["expected_requests"].pop(0)
    elif case == "moved":
        channel.withdraw(rows[0].model_id, reason="drift")
    elif case == "repeat":
        rows.append(rows[0])
    elif case == "checks":
        options["direct_checks"][rows[-1].request_id] = False
    else:
        options["expected_requests"].append("fake")
    with pytest.raises(ValueError):
        channel.record_fields(result, rows, **options)
    assert "field_run" not in result.metadata


@pytest.mark.parametrize(
    "key",
    [
        "run_id",
        "schema",
        "budget",
        "limit",
        "release",
        "status",
        "requests",
        "missing_report",
        "nonfinite",
    ],
)
def test_recount_rejects_tampering_even_with_new_pin(cohort, key):
    from agentfem._result_menu import field_run_brief

    result, pin = _result(cohort)
    saved = result.metadata["field_run"]
    saved.pop("run_id")
    if key == "schema":
        saved["schema"] = "future"
    elif key == "budget":
        saved["budget"]["used"] = 1
    elif key == "limit":
        saved["budget"]["limit"] = 4
    elif key == "release":
        saved["release"]["events"].pop()
    elif key == "status":
        saved["decisions"][0]["status"] = "reference"
    elif key == "requests":
        saved["requests"].append(saved["requests"][0])
    elif key == "missing_report":
        del saved["evaluation"]["test"]
    elif key == "nonfinite":
        saved["decisions"][0]["elapsed_seconds"] = float("nan")
    if key not in ("run_id", "nonfinite"):
        pin = content_fingerprint(saved)
        saved["run_id"] = pin
    with pytest.raises(ValueError):
        af.field_run_summary(saved, expected_run=pin)
    assert field_run_brief(result.metadata) == {"status": "invalid"}


def test_no_authorization_or_review_is_not_a_zero_miss_rate(tmp_path, monkeypatch):
    from agentfem._result_menu import field_run_brief
    from agentfem.results import SimulationResult

    model = _model("fresh")
    review = _review(model)
    current = _activate(_start(tmp_path), review)
    row = _route(current, model)
    result = SimulationResult("demo")
    assert field_run_brief(result.metadata) is None
    current.record_fields(
        result, [row], evaluation=review, expected_requests=[row.request_id]
    )
    text = result.format()
    assert "none resolved" in text and "not authorized" in text

    def unavailable(*args, **kwargs):
        raise ModuleNotFoundError("optional scientific dependency")

    monkeypatch.setattr(af, "field_run_summary", unavailable)
    assert "Field run: unavailable" in result.format()


def test_viewer_notice_follows_manifest_not_neighboring_grid(cohort, tmp_path):
    pytest.importorskip("trame")
    pv = pytest.importorskip("pyvista")
    from agentfem.viewer import build_viewer

    result, _ = _result(cohort)
    grid = pv.ImageData(dimensions=(2, 2, 2)).cast_to_unstructured_grid()
    grid.point_data["U"] = np.zeros((8, 3))
    grid.save(tmp_path / "fields.vtu")
    result.add_artifact("grid", tmp_path / "fields.vtu")
    result.metadata["visualization"] = {"primary_artifact": "grid"}
    path = result.write_manifest(tmp_path / "result.json")
    server = build_viewer(path)
    state, ctrl = server.state, server.controller
    state.ready()
    try:
        ctrl.on_server_ready()
        assert not state.error and "Recorded run: 4/8" in state.field_run_notice
        state.file_selection = "fields.vtu"
        ctrl.open_result()
        assert not state.error and state.field_run_notice == ""
        state.file_selection = "result.json"
        ctrl.open_result()
        assert not state.error and "Reference calls: 2/2" in state.field_run_notice
        result.metadata.pop("field_run")
        result.write_manifest(path)
        ctrl.refresh_result()
        assert not state.error and state.field_run_notice == ""
    finally:
        ctrl.on_server_exited()


def test_field_run_only_recounts_iid_limits_on_opt_in(cohort):
    channel, decisions, options = cohort
    result, pin = _result(cohort)
    saved = result.metadata["field_run"]
    normal = af.field_run_summary(saved, expected_run=pin)
    review = af.field_run_summary(saved, expected_run=pin, iid_confidence=0.95)
    missing = review.pop("iid_miss_limits")
    assert missing["status"] == "unavailable" and "missing" in missing["reasons"]
    assert review == normal
    with pytest.raises(ValueError, match="changed"):
        af.field_run_summary(
            {**saved, "direct_checks": {}}, expected_run=pin, iid_confidence=0.95
        )

    # First four decisions are direct, so no reference calls have to be paid.
    options["direct_checks"] = {r.request_id: True for r in decisions[:4]}
    options["expected_requests"] = list(options["direct_checks"])
    direct = [
        channel.route(
            {"x": [float(i)]},
            model=_model("1"),
            domain=lambda _: True,
            check=lambda *_: True,
        )
        for i in range(10, 14)
    ]
    fresh, pin = _result((channel, direct, {**options, "budget": None}))
    enriched = af.field_run_summary(
        fresh.metadata["field_run"], expected_run=pin, iid_confidence=0.9
    )
    assert enriched["iid_miss_limits"]["among_direct"]["upper"] == pytest.approx(
        1 - 0.05**0.25
    )
