# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Public explicit controls and read-only result access."""

import json
from pathlib import Path

import pytest

pytest.importorskip("dolfinx")
from validation.portability import verify_resident_project as project


def test_resident_project_control(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("实体 controls")
    report = project.qualify(root)
    elastic, plastic, impact = (report["cases"][case] for case in project.CASES)
    for case in report["cases"].values():
        assert case["restart_exact"] and case["measurements"]["committed_windows"] == 3
        assert case["max_abs"]["force_balance_N"] < 2.e-10
        assert case["max_abs"]["energy_balance_J"] < 2.e-14
    assert impact["max_abs"]["retry_gap_m"] < 2.e-12
    assert impact["max_abs"]["onset_gap_m"] < 2.e-12
    assert impact["physics"]["contact_energy_J"] > 0.
    assert impact["physics"]["contact_N"] == pytest.approx(impact["physics"]["base_support_N"])
    assert plastic["physics"]["split_inertia_N"] < -8.
    assert plastic["physics"]["dissipated_J"] > 0.
    assert max(elastic["max_abs"]["ordinary_vs_discrete"].values()) < 1.e-12
    assert plastic["max_abs"]["peeq"] < 1.e-12

    serial = Path("transported")
    cross = project.qualify(serial, reference=root)
    for name, case in cross["cases"].items():
        differences = case["max_abs"]["verified_reference"]
        assert differences.keys() == case["physics"].keys()
        assert max(differences.values()) < 1.e-12
        fields = case["max_abs"]["reference_fields"]
        assert set(fields) == {"U", "UMAG", "Velocity", "Acceleration"}
        assert max(fields.values()) < 1.e-12
        assert case["max_abs"]["reference_seal"] == report["cases"][name]["seal"]
    with pytest.raises(ValueError, match="ordinary FE reference"):
        project.qualify("chained", reference=serial)
    assert not Path("chained").exists()

    def forbidden(*args, **kwargs):
        pytest.fail("Reading an accepted result must not rebuild the step.")

    monkeypatch.setattr(project, "_step", forbidden)
    root = root.rename("returned results")
    assert project.readback(root) == report
    summary = root / "report.json"
    record = json.loads(summary.read_text(encoding="utf-8"))
    record["cases"]["impact_hex8"]["physics"]["kinetic_J"] = 0.
    summary.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="sealed evidence"):
        project.readback(root)
    summary.write_text(json.dumps(report), encoding="utf-8")
    with (root / "j2_tet4" / "fields.h5").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="verified"):
        project.readback(root)
