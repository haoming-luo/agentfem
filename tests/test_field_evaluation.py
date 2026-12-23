import json

import numpy as np
import pytest

from agentfem import learning


def signature():
    return learning.FieldSignature(
        layout="line:two-ends",
        inputs=(learning.FieldEncoding("load", "input", "N", shape=()),),
        outputs=(learning.FieldEncoding("u", "output", "m", shape=(2,)),),
    )


def predict(q):
    return {"u": q["load"][:, None] * np.array([0.0, 0.125])}


def sample(ids, scale=1.0):
    x = {"load": np.array([float(i) for i in ids])}
    return ids, x, {"u": scale * predict(x)["u"]}


def options():
    spec = signature()
    return dict(
        models={"rod": spec.bind(predict, revision="v1", signature=spec)},
        training_ids=["1", "2"],
        validation=sample(("3", "4")),
        calibration_ids=("5", "6", "7", "8"),
        test_ids=("9", "10"),
        limits={"u": {"worst_l2": 0.05}},
        objective=("u", "worst_l2"),
        coverage=0.8,
        load_calibration=lambda ids: sample(ids, 1.01),
    )


def deny(*a):
    pytest.fail("Premature reference access")


@pytest.mark.parametrize(
    "change", ["coverage", "confidence", "zero", "name", "identity", "validation"]
)
def test_infeasible_review_does_not_run_any_model_or_fetch_labels(change):
    p = options()
    p["load_calibration"] = deny
    p["models"]["rod"] = signature().bind(deny, revision="v1", signature=signature())
    if change == "coverage":
        p["coverage"] = 0.99
    elif change == "confidence":
        p["confidence"] = 0.95
    elif change == "zero":
        p["limits"]["u"]["worst_l2"] = 0
    elif change == "name":
        p["models"][" "] = p["models"].pop("rod")
    elif change == "identity":
        p["models"]["alias"] = p["models"]["rod"]
    else:
        p["validation"] = sample(("4",))
    with pytest.raises(ValueError):
        learning.evaluate_fields(**p)


def test_freeze_and_confirm():
    params = options()
    frozen = learning.evaluate_fields(**params)
    assert not frozen["accepted"] and frozen["status"] == "frozen"
    assert frozen["test"] is None
    opened = []

    def load(ids):
        opened.append(ids)
        return sample(ids)

    result = learning.evaluate_fields(
        **params, expected_plan=frozen["plan_id"], load_test=load
    )
    assert opened == [params["test_ids"]]
    assert result["accepted"] and result["test"]["observed_coverage"] == 1
    assert result["plan_id"] == frozen["plan_id"]
    assert json.loads(json.dumps(result)) == result
    failed = learning.evaluate_fields(
        **params,
        expected_plan=frozen["plan_id"],
        load_test=lambda ids: sample(ids, 1.5),
    )
    assert failed["status"] == "test_failed" and not failed["accepted"]


@pytest.mark.parametrize("change", ["ids", "model", "load", "limit", "validation"])
def test_plan_mismatch_before_test(change):
    params = options()
    plan = learning.evaluate_fields(**params)["plan_id"]
    if change == "ids":
        params["test_ids"] = ("11", "12")
    if change == "model":
        params["models"]["rod"] = signature().bind(
            predict, revision="v2", signature=signature()
        )
    if change == "load":
        params["load_calibration"] = lambda ids: sample(ids, 1.02)
    if change == "limit":
        params["limits"]["u"]["worst_l2"] = 0.08
    if change == "validation":
        params["validation"] = sample(("3", "4"), 1.01)
    with pytest.raises(ValueError, match="Frozen plan"):
        learning.evaluate_fields(**params, expected_plan=plan, load_test=deny)


def test_never_open_splits_after_failed_gate():
    p = options()
    p.update(
        load_test=deny, expected_plan="x", load_calibration=deny, test_ids=("1", "7")
    )
    with pytest.raises(ValueError, match="overlap"):
        learning.evaluate_fields(**p)
    p.update(test_ids=("9", "10"), validation=sample(("3", "4"), 1.5))
    assert learning.evaluate_fields(**p)["status"] == "no_candidate"
    p.update(
        validation=sample(("3", "4")), load_calibration=lambda ids: sample(ids, 1.5)
    )
    assert learning.evaluate_fields(**p)["status"] == "calibration_failed"
    p.update(load_calibration=deny)
    p["models"]["coupled"] = signature().bind(
        lambda req: {"u": predict(req)["u"] + req["load"].mean()},
        revision="coupled",
        signature=signature(),
    )
    assert learning.evaluate_fields(**p)["status"] == "incompatible"


@pytest.mark.parametrize(
    "changed",
    [
        {"atol": 0.0001},
        {"rtol": 0.01},
        {"request_id": "different"},
        {"checks": {}},
        {"count": True},
        {"model_id": "other"},
    ],
)
def test_diagnostic_check_cannot_authorize_review(monkeypatch, changed):
    p = options()
    p.update(load_calibration=deny, load_test=deny, expected_plan="x")
    cls = type(p["models"]["rod"])
    original = cls.check
    monkeypatch.setattr(cls, "check", lambda m, x: {**original(m, x), **changed})
    assert learning.evaluate_fields(**p)["status"] == "incompatible"


def test_repeated_groups_and_test_reordering():
    p = options()
    p["calibration_ids"] = ("5", "6", "7", "8", "8")
    plan = learning.evaluate_fields(**p)
    assert plan["calibration"]["group_count"] == 4
    with pytest.raises(ValueError, match="order"):
        learning.evaluate_fields(
            **p, expected_plan=plan["plan_id"], load_test=lambda ids: sample(ids[::-1])
        )


def requests(p):
    return {
        stage: sample(p[f"{stage}_ids"])[1]
        for stage in ("training", "calibration", "test")
    } | {"validation": p["validation"][1]}


def test_precommit_inputs_not_labels_and_reject_aliases_before_calls():
    p = options()
    x = requests(p)
    x["training"]["load"] = np.array([1, 9], dtype=np.int32)
    p.update(
        models={"unseen": signature().bind(deny, revision="v", signature=signature())},
        load_calibration=deny,
    )
    with pytest.raises(ValueError, match="Repeated field input"):
        learning.evaluate_fields(**p, partition_inputs=x)
    x.pop("training")
    with pytest.raises(ValueError, match="partitions"):
        learning.evaluate_fields(**p, partition_inputs=x)


def test_aliases_and_changed_loader_without_training_data():
    p = options()
    p["load_calibration"] = lambda ids: (
        ids,
        sample(("5", "6", "7", "3"))[1],
        sample(ids)[2],
    )
    with pytest.raises(ValueError, match="Repeated field input"):
        learning.evaluate_fields(**p)
    with pytest.raises(ValueError, match="differ from declared"):
        learning.evaluate_fields(**p, partition_inputs=requests(p))


def test_aliases_within_split_not_independent_groups():
    p = options()
    x = requests(p)
    x["test"]["load"][:] = [0.0, -0.0]
    with pytest.raises(ValueError, match="Repeated field input"):
        learning.evaluate_fields(**p, partition_inputs=x)


def test_freeze_pins_every_input_and_enforces_loader_content():
    p = options()
    x = requests(p)
    frozen = learning.evaluate_fields(**p, partition_inputs=x)
    assert set(frozen["partition_inputs"]) == set(x)
    pin = frozen["plan_id"]
    with pytest.raises(ValueError, match="differ from declared"):
        learning.evaluate_fields(
            **p,
            partition_inputs=x,
            expected_plan=pin,
            load_test=lambda ids: (ids, sample(ids[::-1])[1], sample(ids)[2]),
        )
    result = learning.evaluate_fields(
        **p, partition_inputs=x, expected_plan=pin, load_test=sample
    )
    assert result["accepted"]
    x["test"]["load"] += 10
    with pytest.raises(ValueError, match="Frozen plan"):
        learning.evaluate_fields(
            **p, partition_inputs=x, expected_plan=pin, load_test=deny
        )


@pytest.mark.parametrize("stage", ["conformance", "calibration", "test"])
def test_predictor_failure_is_reported_without_private_error_text(stage):
    p = options()
    start = {"conformance": 3, "calibration": 5, "test": 9}[stage]

    def broken(inputs):
        if min(inputs["load"]) >= start:
            raise RuntimeError("/private/path")
        return predict(inputs)

    p["models"]["rod"] = signature().bind(broken, revision="r", signature=signature())
    if stage == "conformance":
        p["load_calibration"] = deny
    pin = learning.evaluate_fields(**p)["plan_id"] if stage == "test" else "no-test"
    report = learning.evaluate_fields(
        **p, expected_plan=pin, load_test=sample if stage == "test" else deny
    )
    assert report["status"] == "predictor_failed" and report["accepted"] is False
    assert report["failure"] == {
        "candidate": "rod",
        "stage": stage,
        "error_type": "RuntimeError",
    }
    assert "/private/path" not in json.dumps(report)


def test_bad_numeric_result_is_not_a_score_or_a_pass():
    p = options()
    p["models"]["rod"] = signature().bind(
        lambda x: {"u": np.full((2, 2), np.nan)}, revision="v", signature=signature()
    )
    report = learning.evaluate_fields(**p)
    assert report["failure"]["error_type"] == "ValueError"
    assert report["status"] == "predictor_failed" and not report["accepted"]


def test_reference_exception_never_attributed_to_candidate():
    p = options()
    p["load_calibration"] = lambda ids: 1 / 0
    with pytest.raises(ZeroDivisionError):
        learning.evaluate_fields(**p)


def test_no_merge_of_adjacent_wide_integer_ids():
    p = options()
    x = requests(p)
    x["training"]["load"] = np.array([2**63, 2**63 + 1], dtype=np.uint64)
    x["test"]["load"][0] = float(2**62)
    assert learning.evaluate_fields(**p, partition_inputs=x)["status"] == "frozen"
    x["test"]["load"][0] = float(2**63)
    with pytest.raises(ValueError, match="Repeated field input"):
        learning.evaluate_fields(**p, partition_inputs=x)


def test_old_plan_compatible_when_optional_manifests_absent():
    record = learning.evaluate_fields(**options())
    assert "partition_inputs" not in record
    assert record["plan_id"].startswith("sha256:")
