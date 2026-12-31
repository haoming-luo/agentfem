# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Deck and saved-field checks do not require a Cast3M installation."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

import numpy as np
import pytest

from validation.cast3m import check_patch
from validation.cast3m.diagnostics import folded_shell


def test_le5_discretization_separates_shear_sampling_and_drilling_rotation():
    receipt = Path(check_patch.__file__).parent / "evidence/2026-12-28/batches-1-9.json"
    readings = json.loads(receipt.read_text())["historical_comparison"]["over_one_percent"]
    observed = {r["quantity"]: r for r in readings if r["case"] == "elas4"}
    full, drill_only, shear_only, reduced = folded_shell.audit()
    for key, name in [("axial_MPa", "sxx_A"), ("tip_m", "uz_tip")]:
        a, b = observed[name]["agentfem"], observed[name]["archive"]
        assert full[key] == pytest.approx(a, rel=1.e-9)
        assert reduced[key] == pytest.approx(b, rel=1.e-9)
        assert abs(shear_only[key] - b) < abs(drill_only[key] - b)


def test_inventory_is_unique_and_retains_the_three_committed_sets():
    inventory = Path(check_patch.__file__).with_name("inputs.csv")
    with inventory.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter(row["cohort"] for row in rows)
    assert counts >= Counter(baseline=78, extension=42, supplement=44)
    assert len({r["input"].casefold() for r in rows}) == len(rows)
    for row in rows:
        assert re.fullmatch(r"[a-zA-Z0-9_-]+\.dgibi", row["input"])
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        assert row["group"].strip()


def test_extension_assignments_cover_remaining_inputs_without_counting_controls():
    root = Path(check_patch.__file__).parent
    with (root/"inputs.csv").open(newline="") as stream:
        added = {r["input"] for r in csv.DictReader(stream) if r["cohort"] in {"supplement", "extension"}}
    batch = json.loads((root/"evidence/2026-12-28/batch-10.json").read_text())
    earlier = {c["case"]+".dgibi" for c in batch["cases"]}
    earlier.update(n+".dgibi" for n in ("ther1", "ther3", "ther4", "equ_chaleur2D", "equ_chaleur3Dtet"))
    with (root/"extension.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["input"] for r in rows} == added - earlier
    assert len(rows) == len(added) - len(earlier)
    for row in rows:
        assert row["owner"] in {"tester-001", "platform"}
        assert row["scope"] in {"assigned", "checked-model", "needs-fv", "needs-mixed-q2", "fv-reconstructed"}
        if row["scope"] == "checked-model":
            assert row["project"] and (root/row["project"]/"case.py").is_file()
        else:
            assert not row["project"]


def test_reconstructed_thermal_checks_are_pinned_and_not_full_project_passes():
    root = Path(__file__).resolve().parents[1]/"validation"/"cast3m"
    with (root/"extension.csv").open(newline="") as stream:
        controls = {row["input"] for row in csv.DictReader(stream) if row["scope"] == "fv-reconstructed"}
    with (root/"inputs.csv").open(newline="") as stream:
        expected = {row["input"]: row["sha256"] for row in csv.DictReader(stream)
                    if row["input"].startswith("equ_chaleur") and "VF" in row["input"]}
    assert controls == expected.keys() and len(controls) == 10
    evidence = root/"evidence"/"2026-12-30-joint"
    report = json.loads((evidence/"cell-heat.json").read_text(encoding="utf-8"))
    assert {name+".dgibi": item["deck_sha256"] for name, item in report["problems"].items()} == expected
    # Two-point Gauss integration independently reconstructs the continuous
    # log-log projection; no stored "passed" flag or solver fit is trusted.
    t = (1 + np.array([-1., 1.]) / np.sqrt(3.)) / 2
    for name, item in report["problems"].items():
        rows = item["levels"]
        errors = np.array([r.get("error", r.get("L2")) for r in rows])
        h = np.array([r["h"] for r in rows])
        x = np.log(h/h[0])
        assert np.all(np.diff(x) < 0) and np.all(errors > 0)
        x -= (x[0] + x[-1]) / 2
        y = np.log(errors/errors[0])
        width = -np.diff(x)[:, None]
        xi = x[:-1, None] - width*t
        yi = y[:-1, None] + np.diff(y)[:, None]*t
        order = np.sum(width*xi*yi) / np.sum(width*xi**2)
        assert order == pytest.approx(item["order"], abs=1.e-12, rel=0)
        if "minimum" in item:
            order_ok = order > item["minimum"]
            field = "residual"
        else:
            order_ok = int(order + .5) == 2
            field = "correction" if "L2" in rows[0] else "second_update"
        precision_ok = errors[-1] < item.get("limit", item.get("finest_limit"))
        assert all(0 <= r[field] <= 1.e-5 for r in rows), name
        assert item["passed"] is bool(order_ok and precision_ok), name
    failed = [name for name, item in report["problems"].items() if not item["passed"]]
    assert failed == ["equ_chaleurVF2_dirneummixte"]


def test_joint_project_evidence_distinguishes_models_from_source_decks():
    root = Path(check_patch.__file__).parent
    evidence = root/"evidence"/"2026-12-30-joint"
    with (root/"inputs.csv").open(newline="") as stream:
        inventoried = {row["sha256"] for row in csv.DictReader(stream)}
    mac, linux = [json.loads((evidence/f"{name}-058711e8.json").read_text(encoding="utf-8"))
                  for name in ("mac", "linux")]
    assert mac["commit"] == linux["commit"]
    assert mac["baseline_commits"] == linux["frozen_commits"]
    projects = {p["name"]: p for p in mac["projects"]}
    assert len(projects) == len(mac["projects"]) == 14
    assert projects.keys() == linux["projects"].keys()
    decks = Counter(p["deck_sha256"] for p in projects.values())
    assert decks.keys() <= inventoried and len(decks) == 13
    assert projects["vibr11"]["deck_sha256"] == projects["vibr11-solid"]["deck_sha256"]
    assert sum(p["claims_passed"] for p in projects.values()) == 45
    # Models hash the generated coordinates too. These three are NOT
    # byte-identical, so they cannot justify reusing a different run.
    drift = {name for name, row in linux["projects"].items() if not row["input_digest_equal"]}
    assert drift == {"vibr11", "vibr11-solid", "vibr14_3d"}
    for name, p in projects.items():
        other = linux["projects"][name]
        assert p["runs"] == 1 and not p["expected_rejections"]
        assert p["batch"] == other["batch"]
        assert len(other["passed"]) == p["claims_passed"]
        if name in drift:
            modal = other["modal"]
            assert modal["connectivity_equal"] and modal["waves_equal"]
            assert modal["vertex_max_delta_m"] == 2.0**-56  # recorded coordinate drift, not a tolerance
    abd = linux["projects"]["vibr14_3d"]["modal"]["replayed_abd"]
    assert all(abd[k]["both_hashes_reproduced"] and abd[k]["max_ulp"] <= 2 for k in "ABD")


def test_patch_reader_rejects_a_changed_output_or_disconnected_node(tmp_path):
    # Independent matrix rotation, not the inverse used by the reader.
    import h5py

    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    c, s = np.cos(np.deg2rad(np.sqrt(360.))), np.sin(np.deg2rad(np.sqrt(360.)))
    world = xyz @ [[c, s, 0], [-s, c, 0], [0, 0, 1]] + [np.sqrt(2), -np.sqrt(3), 0]
    with h5py.File(tmp_path/"LINE.h5", "w") as f:
        f["Frames/0000/Geometry"] = world
        f["Frames/0000/Point/Temperature"] = xyz @ np.sqrt([2., 3., 0.]) + np.sqrt(1.5)
        f["Mesh/Topology"] = [[0, 1, 2, 3]]
    _, points, v = check_patch.read(tmp_path, "LINE", 2)
    np.testing.assert_allclose(check_patch.reference(points, 2, False), v, rtol=0., atol=1.e-14)
    with h5py.File(tmp_path/"LINE.h5", "r+") as f:
        f["Frames/0000/Point/Temperature"][2] += .01
    with pytest.raises(ValueError, match="RMS"):
        check_patch.check(2, tmp_path, tmp_path, tmp_path)
    with h5py.File(tmp_path/"LINE.h5", "r+") as f:
        f["Mesh/Topology"][0, 3] = 2
    with pytest.raises(ValueError, match="mesh"):
        check_patch.read(tmp_path, "LINE", 2)
