# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import json

import h5py
import numpy as np
import pytest

from validation.cast3m import compare_fields as audit


def _save(root):
    batch = root / "suite"
    run = batch / "outputs" / "accepted"
    run.mkdir(parents=True)
    manifest = batch / "receipts" / "runs.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps({"runs": [{"path": "outputs/accepted", "exit": 0}]}))
    files = {}
    for part in ("membrane", "solid"):
        name = f"{part}.integration-points.h5"
        files[f"{part}_integration_points_hdf5"] = name
        with h5py.File(run / name, "w") as data:
            group = data.create_group("rule")
            group.attrs["points_per_cell"] = 2
            group["cell_id"] = [1]
            group["stress"] = [[100., 0.]]
            group["stress"].attrs["unit"] = "Pa"
    (run / "result.json").write_text(json.dumps({"status": "completed", "artifacts": files}))
    return run / name


@pytest.fixture
def pair(tmp_path):
    a, b = tmp_path / "reference", tmp_path / "candidate"
    _save(a)
    return a, b, _save(b)


def test_all_published_domains_not_probes(pair):
    a, b, file = pair
    (a / "probe.integration-points.h5").touch()
    (a / "suite/receipts/runs.json").write_text(json.dumps(
        {"runs": [{"result": "outputs/accepted/result.json", "exit": 0}]}))
    with h5py.File(file, "r+") as data:
        data["rule/stress"][0, 1] = 1.e-8
    report = audit.compare(a, b)
    assert report["passed"] and report["runs"] == 1 and report["files"] == 2
    assert report["datasets"] == 4 and report["equal_datasets"] == 3
    assert report["max_scaled"] == pytest.approx(1.e-10, abs=1.e-24)
    assert "solid.integration-points.h5:/rule/stress" in report["changes"][0]["dataset"]


@pytest.mark.parametrize("defect", [
    "file", "dataset", "nan", "infinity", "out_of_bound", "rule", "unit", "cell_id",
    "empty", "missing_run", "digest", "duplicate",
])
def test_fail_closed(pair, capsys, defect):
    a, b, file = pair
    if defect == "file":
        file.unlink()
    elif defect == "empty":
        a = b = b / "missing"
    elif defect == "missing_run":
        (b / "suite/receipts/runs.json").unlink()
    elif defect in {"digest", "duplicate"}:
        manifest = b / "suite/receipts/runs.json"
        batch = json.loads(manifest.read_text())
        if defect == "digest":
            batch["runs"][0]["result_sha256"] = "0" * 64
        else:
            batch["runs"] *= 2
        manifest.write_text(json.dumps(batch))
    else:
        with h5py.File(file, "r+") as data:
            if defect == "dataset":
                del data["rule/stress"]
            elif defect == "unit":
                data["rule/stress"].attrs["unit"] = "MPa"
            elif defect == "rule":
                data["rule"].attrs["points_per_cell"] = 1
            elif defect == "cell_id":
                data["rule/cell_id"][0] = 2
            else:
                data["rule/stress"][0, 1] = {"nan": np.nan, "infinity": np.inf,
                                             "out_of_bound": 1.e-6}[defect]
    assert audit.main([str(a), str(b)]) != 0
    message = capsys.readouterr().out
    assert not json.loads(message)["passed"] and str(file.parent) not in message
