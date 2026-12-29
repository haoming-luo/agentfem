# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""An installation survey must never infer solve coverage from discovery."""
import importlib.util
import json
from pathlib import Path

import pytest


def observed_result(path, **changes):
    path.touch()
    record = dict(status="exited", return_code=0, process_exit_observed=True,
                  manifest_exists=True, result_manifest=str(path))
    record.update(changes)
    path.with_name("process.json").write_text(json.dumps(record))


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
            observed_result(result)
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
    assert {"field_review", "explicit_shell_press"} <= set(names)
    assert all((root / name / "case.py").is_file() for name in names)


def test_peer_selection_only_runs_reviewed_local_full_inputs(tmp_path):
    import hashlib
    import runpy
    audit = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))
    (tmp_path / "local").mkdir()
    (tmp_path / "local/case.py").write_bytes(b"known")
    row = dict(project="local", verified=True, scope="full", case_sha256=hashlib.sha256(b"known").hexdigest())
    partial = dict(row, project="limited", scope="partial")
    select = audit["matching_projects"]
    assert select(tmp_path, ["local"], [row, partial]) == ["local"]
    for invalid in ([row, row], [partial], [dict(row, project="../incoming")], [dict(row, case_sha256="stale")]):
        with pytest.raises(ValueError):
            select(tmp_path, ["local"], invalid)
    (tmp_path / "local/material.py").write_bytes(b"source")
    reviewed = dict(row, input_sha256=audit["project_inputs"](tmp_path / "local"))
    assert select(tmp_path, ["local"], [reviewed]) == ["local"]
    (tmp_path / "local/material.py").unlink()
    with pytest.raises(ValueError, match="Input mismatch"):
        select(tmp_path, ["local"], [reviewed])
    gate = audit["require_projects"]
    gate([row, partial], ["local"], require_all=False)
    with pytest.raises(ValueError, match="limited"):
        gate([row, partial], ["limited"], require_all=False)
    with pytest.raises(ValueError, match="limited"):
        gate([row, partial], [], require_all=True)


def test_template_timeout_identifies_stage_and_fails_gate(tmp_path, monkeypatch):
    import subprocess
    import runpy
    audit = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))

    def invoke(_, root, stage, *args):
        if stage == "init":
            (root / args[0]).mkdir()
            (root / args[0] / "case.py").write_text("test")
            return 0, {}
        raise subprocess.TimeoutExpired(stage, 150)

    monkeypatch.setitem(audit["audit_project"].__globals__, "invoke", invoke)
    row = audit["audit_project"](Path("cli"), tmp_path, "sample")
    assert not row["verified"] and row["stage"] == "check" and row["code"] == "timeout"
    with pytest.raises(ValueError, match="sample"):
        audit["require_templates"]({"templates": [row]}, ["sample"])


def test_install_inventory_distinguishes_availability_and_declarations():
    import runpy
    audit = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))
    record = audit["capability_inventory"]({
        "runtime": {"platform": {"route": "test"}, "required": {"precompiled_forms": {"available": False}},
                    "execution": {"accelerators": {"hill_surface": {"status": "not_built"}}}},
        "step_providers": [{"name": "declared", "analyses": ["static"]}],
        "unavailable_sections": {"mesh_cells": {"status": "not_checked"}},
    })
    assert record["runtime_limits"]["precompiled_forms"]["available"] is False
    assert record["runtime_limits"]["accelerators"]["hill_surface"] == "not_built"
    assert record["declared_providers"] == {"declared": ["static"]}
    assert record["declarations"]["mesh_cells"] is None
    assert "mesh_cells" in record["unavailable_sections"]


def test_full_length_and_matched_control_never_stop_at_probe(tmp_path, monkeypatch):
    import hashlib
    import runpy
    execution = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))
    audit = execution["audit_examples"]
    name = "numisheet93_draw_bend"
    folder = tmp_path / "inputs" / name
    folder.mkdir(parents=True)
    (folder / "case.py").write_text("local")
    monkeypatch.setitem(audit.__globals__, "reviewed_projects", lambda: (folder.parent, [name], None))
    calls = []

    def invoke(_, cwd, stage, *args, **kwargs):
        if stage == "run":
            calls.append((kwargs["project_args"], kwargs["timeout"]))
            (cwd / "outputs").mkdir()
            observed_result(cwd / "outputs" / "result.json")
            return 0, {"status": "completed", "result_manifest": "outputs/result.json"}
        if stage == "verify":
            return 0, {"verified": True, "seal_id": "record"}
        return 0, {"status": "passed"}

    monkeypatch.setitem(audit.__globals__, "invoke", invoke)
    short = audit(None, tmp_path / "quick")
    full = audit(None, tmp_path / "long", full_length=True, run_timeout=1200)
    peer = audit(None, tmp_path / "paired", match=full, run_timeout=1800)
    assert calls == [(("--until", "0.125"), 150), ((), 1200), ((), 1800)]
    assert execution["coverage"](short)["partial_verified"] == [name]
    assert execution["coverage"](peer)["full_verified"] == [name]
    assert peer[0]["case_sha256"] == hashlib.sha256(b"local").hexdigest()
    for invalid in ([dict(short[0], scope="full")], full + short, [dict(full[0], seal="")]):
        with pytest.raises(ValueError):
            execution["coverage"](invalid)


def test_audit_deadline_goes_to_solver_before_case_options(tmp_path, monkeypatch):
    import runpy
    import subprocess
    audit = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))

    def completed(command, **options):
        assert command[1:] == ["run", "--local-runtime", "--supervise", "--timeout", "17",
                               "--json", "--", "--until", ".5"]
        assert options["timeout"] > 17
        # Stored output is insufficient when the observed worker timed out.
        return subprocess.CompletedProcess(command, 124, '{"status":"completed"}', "")

    monkeypatch.setattr(subprocess, "run", completed)
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        audit["invoke"]("agentfem", tmp_path, "run", "--local-runtime",
                        project_args=("--until", ".5"), timeout=17)
    assert exc.value.timeout == 17


@pytest.mark.parametrize("changes", [dict(status="timed_out"), dict(process_exit_observed=False),
                                     dict(return_code=2), dict(manifest_exists=False)])
def test_manifest_is_not_proof_of_successful_exit(tmp_path, changes):
    import runpy
    audit = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/audit_installed.py"))
    manifest = tmp_path / "result.json"
    observed_result(manifest, **changes)
    with pytest.raises(ValueError, match="process exit"):
        audit["verified_exit"](manifest)
