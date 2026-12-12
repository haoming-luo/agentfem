from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "agent_trial_acceptance.py"
)
SPEC = importlib.util.spec_from_file_location("agent_trial_acceptance", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
agent_trial_acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent_trial_acceptance)


@pytest.mark.parametrize("version", ["0.2.0", "0.3.0"])
def test_agent_trial_requires_installed_fresh_zero_intervention_evidence(
    tmp_path, monkeypatch, version
):
    project = tmp_path / "project"
    project.mkdir()
    transcript = tmp_path / "agent-transcript.md"
    explanation = project / "explanation.md"
    transcript.write_text("fresh task transcript", encoding="utf-8")
    explanation.write_text("reviewed scientific explanation", encoding="utf-8")
    task = tmp_path / "TASK.md"
    review = tmp_path / "REVIEW.md"
    task.write_text("immutable task", encoding="utf-8")
    review.write_text("independent review", encoding="utf-8")
    for name in ("agentfem.toml", "case.py"):
        (project / name).write_text(f"fixture {name}", encoding="utf-8")
    manifest_key = "project/result.json" if version == "0.2.0" else "verified_run_manifest"
    manifest = project / "result.json" if version == "0.2.0" else project / "outputs/001-run/result.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    seal = {"seal_id": "sha256:" + "a" * 64}
    manifest.write_text(json.dumps({"provenance_seal": seal}), encoding="utf-8")
    wheel = tmp_path / "agentfem-0.3.0-py3-none-any.whl"
    wheel.write_bytes(b"candidate wheel")
    contract = tmp_path / "trial-contract.json"
    contract.write_text(
        json.dumps(
            {
                "schema": "agentfem.agent-trial-contract",
                "schema_version": version,
                "agentfem_version": "0.3.0",
                "source_commit": "a" * 40,
                "wheel": wheel.name,
                "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "task": task.name,
                "task_sha256": hashlib.sha256(task.read_bytes()).hexdigest(),
                "review": review.name,
                "review_sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
                "project_directory": "project",
                "required_sequence": [
                    "doctor",
                    "capabilities",
                    "init",
                    "check",
                    "run",
                    "inspect",
                    "verify",
                ],
                "required_outputs": [
                    "project/agentfem.toml",
                    "project/case.py",
                    manifest_key,
                    "project/explanation.md",
                    "agent-transcript.md",
                ],
            }
        ),
        encoding="utf-8",
    )

    records = {
        "doctor": {
            "schema": "agentfem.runtime-report",
            "packages": {"agentfem": "0.3.0"},
            "execution": {
                "mode": "installed_distribution",
                "distribution_mismatch": False,
            },
        },
        "capabilities": {"schema": "agentfem.capabilities"},
        "check": {"status": "passed"},
        "inspect": {
            "schema": "agentfem.simulation-result",
            "trust_level": "verified",
            "provenance_seal": seal,
        },
        "verify": {"status": "verified", "verified": True, "seal_id": seal["seal_id"], "path": str(manifest)},
    }

    def fake_cli(command, *_arguments, cwd):
        assert cwd == project
        return records[command]

    monkeypatch.setattr(agent_trial_acceptance, "_cli", fake_cli)

    report = agent_trial_acceptance.evaluate(
        project,
        agent="fresh-agent",
        transcript=transcript,
        explanation=explanation,
        fresh_context=True,
        human_interventions=0,
        explanation_reviewed=True,
        source_commit="a" * 40,
        wheel=wheel,
        contract=contract,
    )

    assert report["status"] == "passed"
    assert report["schema_version"] == version
    assert report["output_records"][manifest_key]["path"] == str(manifest)
    assert report["installed_wheel"] is True
    assert report["gaps"] == []

    repaired = agent_trial_acceptance.evaluate(
        project,
        agent="fresh-agent",
        transcript=transcript,
        explanation=explanation,
        fresh_context=True,
        human_interventions=1,
        explanation_reviewed=True,
        source_commit="a" * 40,
        wheel=wheel,
        contract=contract,
    )
    assert repaired["status"] == "failed"
    assert any("intervention" in item for item in repaired["gaps"])
    assert report["wheel_sha256"]
    assert report["candidate_identity_verified"] is True
    assert report["transcript_sha256"]
    assert report["output_contract_verified"] is True
    assert report["sequence_contract_verified"] is True
    assert report["path_binding_verified"] is True
    assert report["result_trust_level"] == "verified"

    if version == "0.3.0":
        resolve = agent_trial_acceptance._verified_run_manifest
        assert resolve(project, {}, records["verify"]) is None
        assert resolve(project, records["inspect"], {**records["verify"], "verified": False}) is None
        assert resolve(project / "other", records["inspect"], records["verify"]) is None
        assert not (project / "result.json").exists()

    task.write_text("tampered task", encoding="utf-8")
    tampered = agent_trial_acceptance.evaluate(
        project,
        agent="fresh-agent",
        transcript=transcript,
        explanation=explanation,
        fresh_context=True,
        human_interventions=0,
        explanation_reviewed=True,
        source_commit="a" * 40,
        wheel=wheel,
        contract=contract,
    )
    assert tampered["status"] == "failed"
    assert any("task" in item for item in tampered["gaps"])
