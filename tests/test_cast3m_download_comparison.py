# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare sealed miniature campaigns; no solver or external gallery is needed."""

from hashlib import sha256
import json

import h5py
import numpy as np
import pytest

from agentfem.provenance import seal_manifest
from tools.compare_installed_projects import _load
from validation.cast3m.compare_downloads import compare


def _save(root, *, claim=None, table="station,Fy\nA,10\n", node=None, time=1.0, raw=10.0):
    folder = root / "AgentFEM-beam" / "outputs" / "001-baseline"
    folder.mkdir(parents=True)
    (folder / "loads.csv").write_text(table)
    np.savez(folder / "points.npz", force=[raw])
    files = {"loads": "loads.csv", "points": "points.npz"}
    if node is not None:
        with h5py.File(folder / "mesh.h5", "w") as mesh:
            mesh["cells"] = np.array([[0, node]], dtype=np.uint64)
        (folder / "mesh.xdmf").write_text("<Grid><Topology>mesh.h5:/cells</Topology></Grid>")
        files.update(hdf5="mesh.h5", xdmf="mesh.xdmf")
    check = dict(name="support", kind="verification", status="passed", observable="Fy",
                 reference="force balance", expected=10.0, actual=10.0, relative_tolerance=0.01)
    check.update(claim or {})
    doc = dict(schema="agentfem.simulation-result", status="completed", trust_level="verified",
               metadata={"run": {"run_id": root.name}}, artifacts=files, field_records=[],
               quantity_records=[dict(name="Fy", unit="N", value=10.0)],
               history_records=[dict(name="Fy", unit="N", values=[10.0], abscissa=[time])],
               verification=dict(claims=[check], computed=True, converged=True,
                                 acceptable=True, trust_level="verified"))
    doc["provenance_seal"] = seal_manifest(doc, base=folder, producer_version="1")
    payload = json.dumps(doc).encode()
    (folder / "result.json").write_bytes(payload)
    row = dict(case="beam", run=root.name, claims=1, result_sha256=sha256(payload).hexdigest())
    (root / "receipt.json").write_text(json.dumps(dict(rows=[row], passed=1, total=1)))
    return folder


def test_comparison_rejects_misdirected_run(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _save(a)
    _save(b)
    receipt = b / "receipt.json"
    data = json.loads(receipt.read_bytes())
    data["rows"][0]["run"] = "some-other-run"
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="wrong run identity"):
        compare(a, b)


def test_downloads_allow_table_only_runs_without_weakening_field_audits(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _save(a)
    _save(b)
    with pytest.raises(ValueError, match="Missing field archive"):
        _load(a / "AgentFEM-beam")
    result = compare(a, b)
    assert result["passed"] and not result["differences"]
    assert result["counts"]["observations"] == result["counts"]["contracts"] == 1


@pytest.mark.parametrize("change", [
    {"claim": {"expected": 10.000000001}},
    {"claim": {"relative_tolerance": 0.02}},
    {"claim": {"reference": "different source"}},
    {"time": 1.0 + 1.e-12},
    {"table": "station,Fy\nB,10\n"},
    {"table": "station,Fx\nA,10\n"},
    {"table": "station,Fy\nA,10,0\n"},
    {"table": "station,Fy\nA,nan\n"},
])
def test_contract_clock_and_table_structure_are_not_numerical_noise(tmp_path, change):
    _save(tmp_path / "a")
    _save(tmp_path / "b", **change)
    with pytest.raises(ValueError):
        compare(tmp_path / "a", tmp_path / "b")


@pytest.mark.parametrize("change, kind, passed", [
    ({"claim": {"actual": 10.0 + 5.e-9}}, "observations", True),
    ({"claim": {"actual": 10.0 + 5.e-8}}, "observations", False),
    ({"table": "station,Fy\nA,10.00000005\n"}, "supplements", False),
    ({"raw": 10.0 + 5.e-8}, "supplements", False),
])
def test_changed_measurements_are_reported_even_when_the_deck_passes(tmp_path, change, kind, passed):
    _save(tmp_path / "a")
    _save(tmp_path / "b", **change)
    result = compare(tmp_path / "a", tmp_path / "b")
    assert result["passed"] is passed
    assert result["max_scaled"][kind] == pytest.approx(5.e-10 if passed else 5.e-9)
    assert [diff["kind"] for diff in result["differences"]] == [kind]


def test_one_integer_topology_change_beyond_float_precision_is_rejected(tmp_path):
    _save(tmp_path / "a", node=2**63)
    _save(tmp_path / "b", node=2**63 + 1)
    assert compare(tmp_path / "a", tmp_path / "a")["passed"]
    with pytest.raises(ValueError, match="cells"):
        compare(tmp_path / "a", tmp_path / "b")


@pytest.mark.parametrize("file", ["result.json", "loads.csv"])
def test_receipt_and_artifact_bytes_are_checked_before_comparison(tmp_path, file):
    _save(tmp_path / "a")
    path = _save(tmp_path / "b") / file
    # Whitespace changes the sealed bytes without changing either parsed value.
    path.write_bytes(path.read_bytes().replace(b"10", b" 10", 1))
    with pytest.raises(ValueError, match="changed (manifest|artifact)"):
        compare(tmp_path / "a", tmp_path / "b")
