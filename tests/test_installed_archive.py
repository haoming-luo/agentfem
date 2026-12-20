# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""The consumer must see the same scientific artifacts as the producing job."""
from hashlib import sha256
import json

import pytest

from agentfem.provenance import seal_manifest
from tools.verify_installed_archive import audit, inside


def test_archive_requires_checkpoint_and_exact_run(tmp_path):
    project = tmp_path / "projects/sheet"
    run = project / "outputs/one"
    run.mkdir(parents=True)
    case = b"raise RuntimeError('must never execute this case')"
    (project / "case.py").write_bytes(case)
    checkpoint = run / "final.npz"
    checkpoint.write_bytes(b"accepted state")
    result = {"artifacts": {"checkpoint": checkpoint.name}, "status": "completed"}
    seal = seal_manifest(result, base=run, producer_version="test")
    result["provenance_seal"] = seal
    (run / "result.json").write_text(json.dumps(result))
    item = {"project": "sheet", "case_sha256": sha256(case).hexdigest(),
            "scope": "full", "verified": True, "seal": seal["seal_id"]}
    report = {"projects": [item], "coverage": {"full_verified": ["sheet"]}}
    inventory = tmp_path / "projects.json"
    inventory.write_text(json.dumps(report))
    assert audit(tmp_path)["archive_verified"] == 1
    checkpoint.rename(run / "other.npz")
    issue = audit(tmp_path)["incomplete"]["sheet"]
    assert issue == {"missing": ["final.npz"], "issues": ["AFM-SEAL-004"]}
    checkpoint.write_bytes(b"modified state")
    assert audit(tmp_path)["archive_verified"] == 0
    checkpoint.write_bytes(b"accepted state")
    item["seal"] = "another run"
    inventory.write_text(json.dumps(report))
    assert audit(tmp_path)["archive_verified"] == 0
    report["projects"].append(item)
    inventory.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="duplicate"):
        audit(tmp_path)


@pytest.mark.parametrize("name", ["../escape", "C:/external", "/absolute", r"sub\file"])
def test_inventory_rejects_nonportable_paths(tmp_path, name):
    with pytest.raises(ValueError):
        inside(tmp_path, name)
