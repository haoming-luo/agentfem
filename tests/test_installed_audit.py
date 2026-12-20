# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""An installation survey must never infer solve coverage from discovery."""
import importlib.util
from pathlib import Path

import pytest


def survey(tmp_path, monkeypatch, *, tamper=False):
    path = Path(__file__).parents[1] / "validation/portability/audit_installed.py"
    spec = importlib.util.spec_from_file_location("audit_installed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def invoke(launcher, root, stage, *args):
        if stage == "capabilities":
            return 0, {"runtime": {"platform": {"route": "test"}},
                       "templates": ["future", "ready"],
                       "step_providers": [{"name": "example", "analyses": ["modal"]}]}
        if stage == "init":
            (root / args[0]).mkdir()
            (root / args[0] / "case.py").write_text("test")
        if stage == "run":
            if args[1] == "future":
                return 1, {"error": {"code": "AFM-FORM-UNSUPPORTED"}}
            result = root / args[1] / "result.json"
            result.touch()
            return 0, {"status": "completed", "result_manifest": str(result)}
        if stage == "verify":
            if tamper:
                (root / "ready" / "case.py").write_text("changed")
            return 0, {"verified": True, "seal_id": "verified-run"}
        return 0, {}

    monkeypatch.setattr(module, "invoke", invoke)
    return module.audit(Path("dummy"), tmp_path)


def test_catalog_growth_does_not_imply_execution(tmp_path, monkeypatch):
    unknown, ready = survey(tmp_path, monkeypatch)["templates"]
    assert unknown["stage"] == "run" and not unknown["verified"]
    assert unknown["code"] == "AFM-FORM-UNSUPPORTED"
    assert ready["verified"] and ready["seal"] == "verified-run"


def test_verified_output_cannot_hide_input_mutation(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="input changed"):
        survey(tmp_path, monkeypatch, tamper=True)


def test_baseline_rejects_both_removed_and_failed_templates(tmp_path, monkeypatch):
    import runpy
    require = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))["require_templates"]
    report = survey(tmp_path, monkeypatch)
    require(report, ["ready"])
    with pytest.raises(ValueError, match="absent, future"):
        require(report, ["ready", "future", "absent"])


def test_reviewed_inventory_keeps_standard_projects_in_scope():
    import runpy
    audit = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))
    root, names, _ = audit["reviewed_projects"]()
    assert len(names) >= 26
    assert all((root / name / "case.py").is_file() for name in names)
