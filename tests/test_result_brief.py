# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI answers must be tied to the selected run, not the last file we can find."""
import json
from pathlib import Path
import shutil

import pytest

from agentfem import cli


def call(capsys, *args, code=0):
    assert cli.main([*map(str, args), "--json"]) == code
    return json.loads(capsys.readouterr().out)


def start(tmp_path, capsys, tail=""):
    (tmp_path/"agentfem.toml").write_text(
        '[project]\nname="small"\n[run]\noutput_directory="reports"\n')
    (tmp_path/"case.py").write_text(
        'from agentfem import project, results\n'
        'ctx = project.current_run()\n'
        'out = results.SimulationResult("trial")\n'
        'out.add_quantity("width", 2., unit="mm")\n'
        'out.add_quantity("profile", list(range(5000)))\n'
        'out.add_history("F", list(range(5000)), list(range(5000)), unit="N")\n'
        'ctx.publish(out)\n' + tail)
    return call(capsys, "run", "--project", tmp_path, code=1 if "raise" in tail else 0)


@pytest.mark.parametrize("fail", [False, True])
def test_json_routes_native_output_to_rank_logs_and_restores_streams(tmp_path, capfd, fail):
    import os

    run = start(tmp_path, capfd, (
        'import os, sys\n'
        'os.write(1, b"native mesher\\n")\n'
        'os.write(2, b"native warning\\n")\n'
        'print("python output")\n'
        'print("python warning", file=sys.stderr)\n'
        + ('raise RuntimeError("intentional")\n' if fail else '')
    ))
    assert run["status"] == ("failed" if fail else "completed")
    logs = Path(run["output_directory"]) / "logs"
    assert (logs/"stdout.rank-0.log").read_text().splitlines() == ["native mesher", "python output"]
    assert (logs/"stderr.rank-0.log").read_text().splitlines() == ["native warning", "python warning"]
    os.write(1, b"returned")
    os.write(2, b"restored")
    assert capfd.readouterr() == ("returned", "restored")


def test_templates_explain_the_physical_choice_without_running_cases(capsys):
    catalog = call(capsys, "templates")
    titles = catalog["descriptions"]
    assert set(catalog["templates"]) == set(titles)
    assert len(set(titles.values())) == len(titles)
    assert "2D" in titles["static-solid"] and "reaction" in titles["static-results"]


def test_result_brief_prioritizes_probes_not_provider_contributions():
    from agentfem._result_menu import result_summary

    name = "provider_reaction_force_resultant"
    selected = {"name":"support", "kind":"qoi", "value":[0.,2.,0.], "unit":"N",
                "description":"On the body (XYZ)."}
    record = {"quantity_records":[
        {"name":name, "kind":"diagnostic", "value":[0.,0.,0.]},
        {"name":"reaction_force_resultant", "kind":"diagnostic", "value":[0.,2.,0.]},
        selected]}
    brief = result_summary(record, "result.json")
    assert [x["name"] for x in brief["key_quantities"]] == ["support","reaction_force_resultant"]
    assert brief["key_quantities"][0]["description"] == selected["description"]
    assert result_summary(record, "result.json", names=[name])["key_quantities"][0]["value"] == [0.]*3


def test_brief_follows_explicit_publication_with_custom_metadata(tmp_path, capsys):
    run = start(tmp_path, capsys, (
        'second = results.SimulationResult("second")\n'
        'second.metadata["run"] = {"instrument": "A"}\n'
        'path = ctx.publish(second)\n'
        'other = path.rename(ctx.artifact("measurement.json"))\n'
        'ctx.write_execution("completed", result_manifest=other, structured_result=True)\n'
    ))
    brief = run["result_summary"]
    assert brief["name"] == "second" and brief["run_id"] == run["run_id"]
    assert Path(brief["record"]).name == "measurement.json"
    assert call(capsys, "show", "--project", tmp_path, "--summary") == brief
    assert call(capsys, "show", run["result_manifest"])["metadata"]["run"]["instrument"] == "A"


def test_run_brief_matches_query_without_arrays_or_reexecution(tmp_path, capsys):
    run = start(tmp_path, capsys)
    summary = run["result_summary"]
    manifest = Path(run["result_manifest"])
    assert summary["record"] == str(manifest)
    assert summary["history_count"] == 1 and summary["quantity_count"] == 2
    assert summary["key_quantities"] == [{"name": "width", "unit": "mm", "value": 2.}]
    assert summary["run_id"] == run["run_id"]
    assert summary["trust_level"] != "verified" and not summary["claim_count"]
    assert len(json.dumps(summary)) < 1200
    (tmp_path/"case.py").write_text("raise RuntimeError('do not run')")
    assert call(capsys, "show", "--project", tmp_path, "--summary") == summary
    assert len(call(capsys, "show", manifest)["history_records"][0]["values"]) == 5000
    copy = tmp_path/"copy"
    shutil.copytree(manifest.parent, copy)
    assert call(capsys, "show", copy, "--summary") == dict(summary, record=str(copy/"result.json"))


@pytest.mark.parametrize("state", ["failed", "paused"])
def test_explicit_result_is_not_run_success(tmp_path, capsys, state):
    tail = ("raise ValueError('after publication')" if state == "failed"
            else "ctx.write_execution('paused', structured_result=False)")
    run = start(tmp_path, capsys, tail)
    assert not run["structured_result"] and "result_summary" not in run
    for choice in (("latest", "--project", tmp_path), (run["output_directory"],)):
        selected = call(capsys, "show", *choice, "--summary")
        assert selected["status"] == state and selected["run_id"] == run["run_id"]
        if state == "failed":
            assert "after publication" in selected["error"]["message"]
            assert "traceback" not in selected["error"]
            assert Path(selected["record"]).name == "execution.json"
        call(capsys, "verify", *choice, code=2)
    assert call(capsys, "verify", run["result_manifest"])["verified"]


def test_selected_quantities_never_guess_names_or_components(tmp_path, capsys):
    path = tmp_path/"result.json"
    quantities = [{"name": "reaction", "unit": "N", "value": [5., 6., 7.], "shape": [3]},
                  {"name": "trace", "unit": "m", "value": [0.] * 1000, "shape": [1000]}]
    record = {"schema": "agentfem.simulation-result", "status": "completed",
              "verification": {"acceptable": False, "claims": []}, "quantity_records": quantities}
    path.write_text(json.dumps(record))
    summary = call(capsys, "show", path, "--summary")
    assert summary["acceptable"] is None and len(summary["key_quantities"]) == 1
    assert summary["key_quantities"][0]["value"] == [5., 6., 7.]
    assert cli.main(["show", str(path), "--quantity", "reaction"]) == 0
    assert capsys.readouterr().out.strip() == "reaction: [5.0, 6.0, 7.0] N"
    selected = call(capsys, "show", path, "--quantity", "trace", "--quantity", "reaction")
    assert [item["name"] for item in selected["key_quantities"]] == ["trace", "reaction"]
    error = call(capsys, "show", path, "--quantity", "reaction_x", code=2)
    assert "Available:" in str(error)
    quantities.append(quantities[0])
    path.write_text(json.dumps(record))
    assert "duplicate" in str(call(capsys, "show", path, "--quantity", "reaction", code=2))


def test_latest_rejects_crossed_run_identity(tmp_path, capsys):
    a = start(tmp_path, capsys)
    b = start(tmp_path, capsys)
    assert a["run_id"] != b["run_id"]
    path = Path(b["result_manifest"])
    path.write_bytes(Path(a["result_manifest"]).read_bytes())
    for command in ("show", "verify"):
        error = call(capsys, command, "latest", "--project", tmp_path, code=2)
        assert "AFM-RECORD-IDENTITY" in str(error)
    assert "AFM-RECORD-IDENTITY" in str(call(capsys, "diagnose", path, code=2))
    pointer = path.parent.parent/"latest.json"
    link = json.loads(pointer.read_text())
    link["execution_record"] = Path(a["output_directory"]).name + "/execution.json"
    pointer.write_text(json.dumps(link))
    for command in ("show", "verify", "diagnose"):
        assert "AFM-RECORD-IDENTITY" in str(call(capsys, command, pointer, code=2))


def test_mass_summary_reports_the_actual_ratio_not_the_budget(tmp_path, capsys):
    path = tmp_path/"result.json"
    step = {"mass_scaling_policy": {"maximum_added_mass_ratio": 10.}}
    result = {"schema": "agentfem.simulation-result", "metadata": {"step": step}}
    path.write_text(json.dumps(result))
    assert "numerical_inertia" not in call(capsys, "show", path, "--summary")
    step["numerical_inertia"] = {"added_mass_ratio": 0.125, "material_density_changed": False}
    path.write_text(json.dumps(result))
    summary = call(capsys, "show", path, "--summary")
    assert summary["numerical_inertia"] == step["numerical_inertia"]
    assert cli.main(["show", str(path)]) == 0
    assert "added numerical mass / physical mass: 0.125" in capsys.readouterr().out


def test_wrong_run_rejected_before_publication(tmp_path, capsys):
    from agentfem import project, results
    first = start(tmp_path, capsys)
    ctx = project.current_run(project_root=tmp_path)
    out = results.SimulationResult("wrong")
    out.metadata["run"] = {"run_id": first["run_id"]}
    with pytest.raises(ValueError, match="AFM-RECORD-IDENTITY"):
        ctx.publish(out)
    assert not ctx.manifest_path.exists()


def test_summary_checks_files_next_to_the_manifest_not_cwd(tmp_path, capsys):
    from agentfem import project, results
    start(tmp_path, capsys)
    ctx = project.current_run(project_root=tmp_path)
    result = results.SimulationResult("trial")
    field = ctx.artifact("data/mesh.xdmf")
    field.write_text("<Xdmf/>")
    result.add_artifact("mesh", field)
    result.metadata["visualization"] = {"primary_artifact": "mesh"}
    ctx.publish(result)
    text = (ctx.output_directory/"summary.md").read_text()
    assert "MISSING" not in text and str(tmp_path) not in text
    assert "visualization: data/mesh.xdmf" in text and "record: result.json" in text


def test_files_and_result_menu_check_the_same_frame_set(tmp_path, capsys):
    folder = tmp_path/"frames"
    folder.mkdir()
    record = {"schema": "agentfem.simulation-result", "artifacts": {"process_arrays": "frames"},
              "metadata": {"visualization": {"kind": "accepted_time_series",
                                              "storage": "frame_files", "frame_count": 2}}}
    path = tmp_path/"result.json"
    path.write_text(json.dumps(record))
    for name in ("mesh.h5", "frame-0000.h5"):
        (folder/name).touch()
    for missing in (True, False):
        if not missing:
            (folder/"frame-0001.h5").touch()
        menu = call(capsys, "show", path)["result_menu"]
        files = call(capsys, "show", path, "--files", code=2 if missing else 0)["files"]
        assert files == menu["files"]
        assert files[0]["exists"] is not missing
        assert bool(call(capsys, "show", path, "--summary")["missing_files"]) == missing
