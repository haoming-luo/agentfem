# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import json

import h5py
import numpy as np
import pytest

from tools import compare_installed_projects as audit


def _save(root, values, *, center="Node", change=None):
    project = root / "nested" / "case"
    run = project / "outputs" / "001-demo"
    run.mkdir(parents=True)
    (project / "agentfem.toml").touch()
    record = {
        "status": "completed", "trust_level": "computed",
        "metadata": {"run": {"root": str(root)}, "field_output": {"frame_times": [0.0]}},
        "quantity_records": [{"name": "gap", "unit": "m", "value": 0.0}],
        "history_records": [{"name": "load", "abscissa": [0.0, 1.0], "abscissa_unit": "s",
                             "values": [4.0, 123456.5], "unit": "N"}],
        "field_records": [{"name": "U", "unit": "m", "location": "nodes"}],
    }
    if change:
        change(record)
    (run / "result.json").write_text(json.dumps(record))
    (run / "mesh.xdmf").write_text(
        f'<Grid><Time Value="0"/><Attribute Name="U" Center="{center}">'
        '<DataItem>mesh.h5:/U</DataItem></Attribute></Grid>'
    )
    with h5py.File(run / "mesh.h5", "w") as archive:
        archive["U"] = values
    return run


def test_exact_counts_and_unrounded_deltas(tmp_path, capsys):
    before, after = tmp_path / "before", tmp_path / "after"
    _save(before, [3.0, 4.0])
    _save(after, [3.0, 4.00000000000001],
          change=lambda rec: rec["quantity_records"][0].update(value=1e-15))
    assert audit.main([str(before), str(before)]) == 0
    exact = json.loads(capsys.readouterr().out)
    assert exact["counts"]["equal_projects"] == exact["counts"]["equal_arrays"] == 1
    assert audit.main([str(before), str(after)]) != 0
    text = capsys.readouterr().out
    assert str(tmp_path) not in text and "123456.5" not in text
    report = json.loads(text)
    assert report["counts"]["equal_histories"] == 1
    quantity, field = report["differences"]
    assert quantity["name"] == "gap" and quantity["relative_l2"] is None
    assert field["project"] == "nested/case" and field["name"] == "mesh.h5:/U"
    assert field["max_abs"] > 0 and field["relative_l2"] == field["max_abs"] / 5


@pytest.mark.parametrize("values, issue", [
    ([1.0, np.inf], "nonfinite"), ([1.0], "shape"), ([1, 2], "dtype"),
])
def test_incompatible_data_do_not_hide_other_differences(tmp_path, values, issue):
    def change(record):
        record["status"] = "paused"
        record["history_records"][0].update(unit="kN", abscissa=[0.0, 2.0])
        record["quantity_records"].clear()

    _save(tmp_path / "a", [1.0, 2.0])
    run = _save(tmp_path / "b", values, center="Cell", change=change)
    with h5py.File(run / "mesh.h5", "a") as archive:
        archive["extra"] = [0]
    report = audit.compare(tmp_path / "a", tmp_path / "b")
    changes = report["differences"]
    assert {issue, "added", "removed", "unit", "not_completed"} <= {d["issue"] for d in changes}
    assert any(d.get("component") == "abscissa" for d in changes)
    assert any(d["kind"] == "xdmf" for d in changes)
    assert report["counts"]["equal_histories"] == 0


def test_missing_projects_and_ambiguous_records_are_not_equal(tmp_path):
    root = tmp_path / "left"
    _save(root, [1.0], change=lambda rec: rec["quantity_records"].extend(rec["quantity_records"]))
    assert audit.compare(root, tmp_path / "missing")["differences"][0]["issue"] == "removed"
    assert audit.compare(root, root)["differences"][0]["issue"] == "invalid_data"


def test_topology_delta_does_not_wrap_or_round_to_zero(tmp_path):
    _save(tmp_path / "a", np.array([2**63 + 1], dtype=np.uint64))
    _save(tmp_path / "b", np.array([2**63], dtype=np.uint64))
    (change,) = audit.compare(tmp_path / "a", tmp_path / "b")["differences"]
    assert change["max_abs"] == 1
