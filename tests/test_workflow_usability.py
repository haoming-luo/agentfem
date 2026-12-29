# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import copy
import json
import sys
from types import SimpleNamespace

import pytest
from agentfem import cli, provenance, results
from agentfem.results import compare_records


def record(value=2., unit="m", *, name="example", **inputs):
    result = results.SimulationResult(name, scientific_inputs=inputs)
    result.add_quantity("displacement", value, unit=unit)
    result.add_history("reaction", [0., 1.], [0., 10.], unit="N")
    return result.manifest(include_histories=True)


def test_compare_nonmutating_with_absolute_zero_reference():
    a, b = record(0.), record(1e-9)
    original = copy.deepcopy((a, b))
    comparison = compare_records(a, b, quantities=["displacement"], atol=1e-8)
    assert comparison["status"] == "within_tolerance"
    assert comparison["checks"][0]["relative_l2_error"] is None
    assert (a, b) == original
    assert compare_records(a, b, quantities=["displacement"])["status"] == "outside_tolerance"


def test_compare_undeclared_inputs_do_not_imply_equivalence():
    a, b = record(), record(1.)
    assert a["scientific_inputs"] == b["scientific_inputs"]
    assert a["scientific_inputs"]["complete"] is False
    comparison = compare_records(a, b, quantities=["displacement"])
    assert comparison["scientific_inputs_equal"] is None
    assert comparison["status"] == "outside_tolerance"
    assert comparison["reference_trust"] == a["trust_level"]
    assert comparison["candidate_trust"] == b["trust_level"]


@pytest.mark.parametrize("force, equal", [(10., True), (5., False)])
def test_compare_only_declared_inputs_across_result_names_and_json(force, equal):
    a = record(name="reference", force_N=10.)
    b = record(name="candidate", force_N=force)
    comparison = compare_records(a, json.loads(json.dumps(b)), quantities=["displacement"])
    assert comparison["scientific_inputs_equal"] is equal
    assert comparison["scientific_inputs_scope"] == "declared_inputs_only"
    assert comparison["status"] == "within_tolerance"


@pytest.mark.parametrize("invalid", [
    None, {}, "legacy", {"force_N": 10.}, provenance.scientific_input_manifest({}),
    provenance.scientific_input_manifest({"load": object()}),
    provenance.scientific_input_manifest([10.]),
])
def test_compare_missing_or_incomplete_input_identity_is_unknown(invalid):
    a, b = record(force_N=10.), record()
    b["scientific_inputs"] = invalid
    for left, right in ((a, b), (b, a), (b, b)):
        comparison = compare_records(left, right, quantities=["displacement"])
        assert comparison["scientific_inputs_equal"] is None
        assert comparison["status"] == "within_tolerance"


@pytest.mark.parametrize("change", [
    {"schema": "legacy"}, {"schema_version": "0.0.1"}, {"complete": 1}, {"complete": False},
    {"missing": None}, {"missing": [{"path": "load"}]}, {"label": "changed"},
    {"record": {"force_N": 5.}}, {"record": {"force_N": float("nan")}}, {"fingerprint": None},
])
def test_compare_identical_malformed_input_manifests_are_not_evidence(change):
    a = record(force_N=10.)
    a["scientific_inputs"].update(change)
    assert compare_records(a, a, quantities=["displacement"])["scientific_inputs_equal"] is None


def test_compare_stale_complete_flag_cannot_hide_an_opaque_input():
    a = record(loads=[object()])
    a["scientific_inputs"].update(complete=True, missing=[])
    assert compare_records(a, a, quantities=["displacement"])["scientific_inputs_equal"] is None


@pytest.mark.parametrize("unit", ["mm", None, ""])
def test_units_fail_closed(unit):
    assert compare_records(record(), record(unit=unit), quantities=["displacement"])["status"] == "incompatible"


def test_history_no_implicit_resampling():
    a, b = record(), record()
    assert compare_records(a, b, histories=["reaction"])["status"] == "within_tolerance"
    b["history_records"][0]["abscissa"] = [0., 1.000001]
    assert compare_records(a, b, histories=["reaction"])["status"] == "incompatible"
    del b["history_records"][0]["values"]
    assert compare_records(a, b, histories=["reaction"])["status"] == "incompatible"


@pytest.mark.parametrize("change", ["nan", "shape", "missing", "duplicate", "failed"])
def test_bad_inputs(change):
    a, b = record(), record()
    if change == "nan":
        b["quantity_records"][0]["value"] = float("nan")
    elif change == "shape":
        b["quantity_records"][0]["value"] = [2., 2.]
    elif change == "missing":
        b["quantity_records"] = []
    elif change == "duplicate":
        b["quantity_records"] *= 2
    else:
        b["status"] = "failed"
    if change in ("duplicate", "failed"):
        with pytest.raises(ValueError, match="AFM-COMPARE-RECORD"):
            compare_records(a, b, quantities=["displacement"])
    else:
        assert compare_records(a, b, quantities=["displacement"])["status"] == "incompatible"


@pytest.mark.parametrize("kwargs", [{}, {"quantities": ["displacement", "displacement"]},
    {"quantities": ["displacement"], "rtol": -1},
    {"quantities": ["displacement"], "atol": float("inf")}])
def test_invalid_selection_and_tolerances(kwargs):
    with pytest.raises(ValueError, match="AFM-COMPARE"):
        compare_records(record(), record(), **kwargs)


def test_cli_compare_and_missing_files(tmp_path, capsys):
    left, right = tmp_path / "a.json", tmp_path / "b.json"
    a, b = record(), record(3.)
    left.write_text(json.dumps(a))
    right.write_text(json.dumps(b))
    args = ["compare", str(left), str(right), "--quantity", "displacement", "--atol", "0", "--json"]
    assert cli.main(args) == 2
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["status"] == "outside_tolerance"
    assert comparison["scientific_inputs_equal"] is None
    assert cli.main(args[:-1]) == 2
    assert "max abs: 1 m" in capsys.readouterr().out
    a["artifacts"] = {"fields": "missing.xdmf"}
    left.write_text(json.dumps(a))
    assert cli.main(["show", str(left), "--files", "--json"]) == 2
    shown = json.loads(capsys.readouterr().out)
    assert shown["files"][0]["path"] == str(tmp_path / "missing.xdmf")
    assert not shown["files"][0]["exists"]


def test_preflight_does_not_execute_case(tmp_path, monkeypatch, capsys):
    (tmp_path / "case.py").write_text("raise RuntimeError('must not execute')")
    (tmp_path / "agentfem.toml").write_text('[project]\nname="safe"\nentrypoint="case.py"\n')
    monkeypatch.setattr(cli.platforms, "runtime_report", lambda: SimpleNamespace(
        solver_ready=False, summary=lambda: {"solver_ready": False}))
    assert cli.main(["check", "--project", str(tmp_path), "--runtime", "--json"]) == 2
    check = json.loads(capsys.readouterr().out)
    assert check["model_executed"] is False
    assert any("AFM-PREFLIGHT-RUNTIME" in e for e in check["errors"])


def test_summary_bounds_file_list_without_changing_manifest(tmp_path):
    from agentfem import presentation
    data = record()
    data["artifacts"] = {str(i): f"checkpoint-{i}.npz" for i in range(10)}
    data["artifacts"].update(fields="fields.xdmf", duplicate="fields.xdmf")
    original = copy.deepcopy(data)
    text = presentation.format_result(data, tmp_path / "result.json")
    assert "files: fields.xdmf" in text
    assert "+ 5 more files" in text
    assert data == original


@pytest.mark.parametrize("case", ["unassessed", "failed_claim", "required_quality"])
def test_empty_evidence_is_not_presented_as_a_failed_verification(tmp_path, case):
    from agentfem import presentation
    data = record()
    data["status"] = "partial"
    data["verification"] = {"acceptable": False, "claims": []}
    if case == "failed_claim":
        data["verification"]["claims"] = [{"name": "equilibrium", "status": "failed"}]
    elif case == "required_quality":
        data["verification"]["minimum_trust_level"] = "verified"
    original = copy.deepcopy(data)
    text = presentation.format_result(data, tmp_path / "result.json")
    assert ("verification: not assessed" in text) == (case == "unassessed")
    assert ("verification: not accepted" in text) == (case != "unassessed")
    assert data == original  # Human wording never changes the actual decision.


def test_malformed_artifacts_and_string_selection(tmp_path, capsys):
    with pytest.raises(ValueError, match="AFM-COMPARE-SELECTION"):
        compare_records(record(), record(), quantities="displacement")
    path = tmp_path / "result.json"
    data = record()
    data["artifacts"] = []
    path.write_text(json.dumps(data))
    assert cli.main(["show", str(path), "--files", "--json"]) == 2
    assert "AFM-RECORD-ARTIFACTS" in capsys.readouterr().out


def test_explicit_stations_and_vector_histories(tmp_path, capsys):
    a, b = record(), record()
    a["history_records"][0].update(value_shape=[2], values=[[0., 1.], [10., 3.]])
    b["history_records"][0].update(abscissa=[0., .5, 1.], sample_count=3, value_shape=[2], values=[[0., 1.], [5., 2.], [10., 3.]])
    original = copy.deepcopy((a, b))
    opts = dict(histories=["reaction"], stations=[.25, .5], sampling="linear")
    assert compare_records(a, b, **opts)["status"] == "within_tolerance"
    assert compare_records(a, b, **dict(opts, sampling="exact"))["status"] == "incompatible"
    assert compare_records(a, b, **dict(opts, stations=[1.1]))["status"] == "incompatible"
    assert (a, b) == original
    b["history_records"][0]["values"][1][1] += 1.
    paths = [tmp_path / f"{k}.json" for k in ("a", "b")]
    for path, data in zip(paths, (a, b)):
        path.write_text(json.dumps(data))
    assert cli.main(["compare", *map(str, paths), "--history", "reaction", "--atol", "0",
                     "--station", ".25", "--station", ".5", "--sampling", "linear", "--json"]) == 2
    check = json.loads(capsys.readouterr().out)["checks"][0]
    assert check["maximum_error_station"] == .5 and check["maximum_absolute_error"] == 1.
    b["history_records"][0]["abscissa_unit"] = "ms"
    assert compare_records(a, b, **opts)["status"] == "incompatible"


@pytest.mark.parametrize("stations", [None, [], [1., 1.], [1., 0.], [float("nan")], [True], [0., True]])
def test_reject_bad_common_stations(stations):
    with pytest.raises(ValueError, match="AFM-COMPARE-STATIONS"):
        compare_records(record(), record(), histories=["reaction"], stations=stations, sampling="linear")


def test_result_evidence_does_not_infer_validation(tmp_path, capsys):
    data = record()
    data["quantity_records"][0]["name"] = "relative_force_balance_error"
    path = tmp_path/"result.json"
    path.write_text(json.dumps(data))
    assert cli.main(["inspect", str(path), "--evidence", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["balances"]["moment"] is None
    assert info["balances"]["force"]["relative_force_balance_error"]["value"] == 2.
    assert info["file_integrity"] is None
    assert info["independent_physical_validation"] == "not_performed_by_this_command"
    assert cli.main(["verify", str(path), "--evidence", "--json"]) in (0, 2)
    checked = json.loads(capsys.readouterr().out)
    assert checked["file_integrity"] is not None
    assert checked["recorded_verification"] == info["recorded_verification"]


def test_csv_contains_only_compared_samples(tmp_path):
    import csv
    a, b = record(), record()
    b["history_records"][0].update(abscissa=[0., .5, 1.], values=[0., 5., 10.], sample_count=3)
    paths = [tmp_path / f"{k}.json" for k in ("a", "b")]
    for path, data in zip(paths, (a, b)):
        path.write_text(json.dumps(data))
    dest = tmp_path/"comparison.csv"
    args = ["compare", *map(str, paths), "--history", "reaction", "--atol", "0",
            "--station", ".25", "--sampling", "linear", "--csv", str(dest)]
    assert cli.main(args) == 0
    with dest.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["station"] == "0.25"
    assert rows[0]["reference"] == rows[0]["candidate"] == "2.5"
    assert rows[0]["axis_unit"] == "s" and rows[0]["unit"] == "N"
    before = dest.read_bytes()
    assert cli.main(args) != 0
    assert dest.read_bytes() == before


def test_inspect_curve_uses_saved_path_coordinate(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    source, plot = tmp_path/"result.json", tmp_path/"path.png"
    data = record()
    data["history_records"][0].update(abscissa_name="distance", abscissa_unit="mm")
    source.write_text(json.dumps(data))
    args = ["inspect", str(source), "--history", "reaction", "--plot", str(plot), "--json"]
    assert cli.main(args) == 0
    curve = json.loads(capsys.readouterr().out)
    assert curve["abscissa_name"] == "distance" and curve["abscissa_unit"] == "mm"
    assert plot.read_bytes().startswith(b"\x89PNG")
    assert cli.main(args) != 0


@pytest.mark.parametrize("has_mumps", [False, True])
def test_runtime_prerequisites_are_explicit_and_do_not_execute(tmp_path, monkeypatch, capsys, has_mumps):
    # A serial installation may provide MUMPS independently of PETSc.
    provider = SimpleNamespace(Context=object, MUMPSError=RuntimeError)
    monkeypatch.setitem(sys.modules, "mumps", provider if has_mumps else None)
    from dataclasses import replace
    from agentfem import platforms

    (tmp_path / "case.py").write_text("raise AssertionError('case was executed')")
    (tmp_path / "agentfem.toml").write_text('[project]\nname="safe"\nentrypoint="case.py"\n')
    report = replace(platforms.runtime_report(), required={"precompiled_forms": {
        "available": True, "inspection": "loaded", "scopes": ["demo"]}})
    monkeypatch.setattr(platforms, "runtime_report", lambda: report)
    from agentfem import feedback
    monkeypatch.setattr(feedback, "observe_cli", lambda *a, **kw: pytest.fail("must stay local"))
    args = ["check", "--project", str(tmp_path), "--json", "--require-runtime", "forms:demo"]
    assert cli.main(args) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["runtime_requirements"][0]["status"] == "available"
    assert record["model_executed"] is False and record["model_compatibility"] == "not_checked"
    for name in ("forms:demo", "mumps", "jit", "forms:absent", "typo"):
        args.extend(("--require-runtime", name))
    assert cli.main(args) == 2
    items = json.loads(capsys.readouterr().out)["runtime_requirements"]
    mumps = "available" if has_mumps else "unsupported"
    assert [r["status"] for r in items] == ["available", mumps, "unsupported", "unsupported", "unknown"]
    assert all(r["next_action"] for r in items if r["status"] != "available")
    assert not (tmp_path / "outputs").exists()
