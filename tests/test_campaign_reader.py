"""A finished campaign is readable without importing a case or resuming it."""

import json

import pytest

from agentfem import campaigns, datasets
from agentfem.provenance import content_fingerprint


def evaluate(values):
    return {"square": values["x"] ** 2}


@pytest.fixture
def finished(tmp_path):
    space = campaigns.ParameterSpace.create(campaigns.RealParameter("x", 0.0, 2.0))
    campaign = campaigns.create(
        name="reader",
        parameter_space=space,
        evaluate=evaluate,
        outputs=(datasets.Quantity("square"),),
    )
    plan = campaigns.explicit(space, ({"x": 0.5}, {"x": 1.5}))
    result = campaign.run(plan, output_directory=tmp_path)
    assert result.valid and result.scientific_inputs["complete"]
    return campaign, plan, tmp_path


def test_read_records_respects_latest_plan_without_running(finished, monkeypatch):
    campaign, plan, root = finished
    reverse = campaigns.explicit(plan.space, tuple(reversed(plan.samples)))
    result = campaign.run(reverse, output_directory=root)
    assert all(x.reused for x in result.records)
    monkeypatch.setattr(
        campaigns.Campaign, "run", lambda *a, **k: pytest.fail("unexpected solve")
    )
    fingerprint = content_fingerprint(json.loads((root / "report.json").read_bytes()))
    records = campaigns.read_records(root, expected_report=fingerprint)
    assert [r.outcome.outputs["square"] for r in records] == [2.25, 0.25]
    assert [r.case.index for r in records] == [0, 1]
    assert all(r.reused for r in records)
    with pytest.raises(ValueError, match="report"):
        campaigns.read_records(root, expected_report="wrong")


def test_snapshot_receipt_is_read_only(finished):
    campaign, plan, root = finished
    for path in (root / "cases").glob("*.json"):
        raw = json.loads(path.read_bytes())
        raw.pop("record_digest")
        raw["resume_key"] = content_fingerprint(raw.pop("reuse_key"))
        raw["record_fingerprint"] = content_fingerprint(raw)
        path.write_text(json.dumps(raw))
    assert len(campaigns.read_records(root)) == 2
    assert "record_fingerprint" in json.loads(path.read_bytes())
    assert not any(r.reused for r in campaign.run(plan, output_directory=root).records)


@pytest.mark.parametrize(
    "mutation",
    [
        "delete",
        "unsealed",
        "mixed",
        "value",
        "rehashed",
        "runtime",
        "incomplete",
        "duplicate",
        "failed",
        "wrong_id",
        "wrong_key",
        "malformed",
        "missing_plan",
    ],
)
def test_incomplete_or_inconsistent_campaign_rejected(finished, mutation):
    _, _, root = finished
    path = next((root / "cases").glob("*.json"))
    data = json.loads(path.read_bytes())
    report_path = root / "report.json"
    report = json.loads(report_path.read_bytes())
    if mutation == "delete":
        path.unlink()
    elif mutation == "missing_plan":
        (root / "plan.json").unlink()
    elif mutation == "malformed":
        path.write_text("not json")
    elif mutation == "runtime":
        report["runtime"]["identity"]["extra"] = "other"
    elif mutation == "incomplete":
        report["scientific_inputs"]["complete"] = False
    elif mutation == "duplicate":
        report["records"][1] = report["records"][0]
    elif mutation == "failed":
        report["records"][0]["status"] = "failed"
    elif mutation == "wrong_id":
        report["records"][0]["case"]["case_id"] = "../other"
    else:
        if mutation == "unsealed":
            data.pop("record_digest")
        if mutation == "mixed":
            data["record_fingerprint"] = data.pop("record_digest")
        if mutation in ("value", "rehashed"):
            data["outcome"]["outputs"]["square"] = 999
        if mutation == "wrong_key":
            data["reuse_key"]["runtime"] = "different"
        if mutation in ("wrong_key", "rehashed"):
            data.pop("record_digest")
            data["record_digest"] = content_fingerprint(data)
        path.write_text(json.dumps(data))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        campaigns.read_records(root)
