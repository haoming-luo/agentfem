# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Audit installed reports without loading a candidate solver or extension."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from agentfem.backends._form_pack import binding_digest
from tools.verify_portable_results import compare_catalogs, compare_operators
from validation.portability.verify_stiffness import required_patches


def test_mixed_comparison_rejects_common_wrong_answers_and_individual_drift():
    from copy import deepcopy
    from validation.portability.compare_mixed_patches import compare

    folder = Path(__file__).resolve().parents[1] / "validation/cast3m/evidence/2026-12-30"
    receipt = json.loads((folder / "mixed-plane-installed.json").read_text(encoding="utf-8"))
    baseline = receipt["macos_arm64_petsc_readings"]
    assert not any(compare([baseline, baseline]).values())
    row = deepcopy(baseline)
    row["alternating"]["limitT3"]["peak_Pa"] = -100000.
    with pytest.raises(ValueError, match="physical verdict"):
        compare([row, row])
    row = deepcopy(baseline)
    row["mixed"]["0.499999"]["refinement"]["P2_P1"]["40"]["peak_Pa"] += .02
    with pytest.raises(ValueError, match="mean_Pa spread"):
        compare([baseline, row])
    row = deepcopy(baseline)
    row["ther3"]["surf"]["convection"]["installed_W"] = 4500.
    with pytest.raises(ValueError, match="power control"):
        compare([row, row])
    row["ther3"]["surf"]["convection"]["installed_W"] = float("nan")
    with pytest.raises(ValueError, match="Invalid reading"):
        compare([baseline, row])


def test_form_pack_comparison_uses_physical_keys_not_platform_names(tmp_path):
    a, b = tmp_path / "mac", tmp_path / "windows"
    for root, suffix in ((a, ".so"), (b, ".pyd")):
        root.mkdir()
        raw = root.name.encode()
        (root / ("libffcx_forms_123" + suffix)).write_bytes(raw)
        manifest = {
            "runtime": {"machine": root.name, "platform": root.name, "extension": suffix,
                        "scalar": "float64"},
            "groups": {"first": ["elastic"], "second": ["elastic"]},
            "forms": {"elastic": {"module": "libffcx_forms_123", "symbol": "form_abc",
                                  "sha256": sha256(raw).hexdigest()}},
        }
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
    counts = compare_catalogs(a, b)
    assert counts["references"] == 2 and counts["unique_keys"] == 1
    (b / "libffcx_forms_123.pyd").write_bytes(b"corrupted")
    with pytest.raises(AssertionError):
        compare_catalogs(a, b)
    (b / "libffcx_forms_123.pyd").write_bytes(raw)
    manifest["groups"]["second"] = ["unknown"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        compare_catalogs(a, b)


def test_offline_audit_checks_group_membership_and_hashes_each_binary_once(tmp_path, monkeypatch):
    roots = tmp_path / "mac", tmp_path / "windows"
    reads = []
    read = Path.read_bytes

    def counted(path):
        reads.append(path)
        return read(path)

    for root, suffix in zip(roots, (".so", ".pyd"), strict=True):
        root.mkdir()
        data = root.name.encode()
        name = "libffcx_forms_cafe"
        (root / (name + suffix)).write_bytes(data)
        forms = {key: dict(module=name, symbol="form_" + key, sha256=sha256(data).hexdigest())
                 for key in ("a", "b")}
        groups = {"first": ["a"], "second": ["a", "b"]}
        manifest = dict(forms=forms, groups=groups, bindings_sha256=binding_digest(forms, groups),
                        runtime=dict(machine=root.name, platform=root.name, extension=suffix))
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
    monkeypatch.setattr(Path, "read_bytes", counted)
    counts = compare_catalogs(*roots)
    assert len(reads) == 2
    assert counts["candidate_bytes"] == len(data)
    groups["first"] = ["b"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError, match="bindings changed"):
        compare_catalogs(*roots)


def test_replay_requires_unchanged_inputs_and_reproducible_candidate(tmp_path, monkeypatch):
    import numpy as np
    from tools import verify_standard_parity as parity

    a, b = tmp_path / "control", tmp_path / "archive"
    mesh = b"input"
    name = "model"
    record = {"case_sha256": sha256(b"case").hexdigest()}
    trace = {**record, "meshes": [{"file": "mesh-0.msh", "sha256": sha256(mesh).hexdigest()}]}
    for root in (a, b):
        (root / name).mkdir(parents=True)
        (root / name / "case.py").write_bytes(b"case")
        (root / "meshes.json").write_text(json.dumps(trace))
    (b / "mesh-0.msh").write_bytes(mesh)
    samples = {"Cell": np.ones(3)}
    altered = {"Cell": np.zeros(3)}
    monkeypatch.setattr(parity, "gather", lambda project: samples)
    with pytest.raises(AssertionError):
        parity.field_errors({"Cell": np.ones(2)}, samples, name)
    with pytest.raises(AssertionError):
        parity.replay_fields(name, record, a, b, altered, samples)
    parity.replay_fields(name, record, a, b, samples, samples)
    (b / "mesh-0.msh").write_bytes(b"changed")
    with pytest.raises(AssertionError):
        parity.replay_fields(name, record, a, b, samples, samples)


def test_operator_comparison_rejects_missing_and_wrong_values(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    values = dict.fromkeys(required_patches(legacy=True), 0.)
    values.update({"tet15-stiffness": 1440., "tet15-force": -28.8})
    a.write_text(json.dumps(values))
    assert len(values) == 30
    assert not any(compare_operators(a, a).values())
    with pytest.raises(AssertionError, match="Missing"):
        compare_operators(a, a, require_current=True)
    for key, wrong in (("PK1-0.01", 1.1e-12), ("tet15-force", 28.8), ("tet15-stiffness", None)):
        changed = dict(values)
        if wrong is None:
            del changed[key]
        else:
            changed[key] = wrong
        b.write_text(json.dumps(changed))
        with pytest.raises(AssertionError):
            compare_operators(a, b)


def test_operator_release_floor_is_independent_of_report_agreement(tmp_path):
    report = tmp_path / "measurements.json"
    values = dict.fromkeys(required_patches(), 1.)
    assert len(values) == 68
    previous = {k: v for k, v in values.items() if not k.startswith("hex20-")}
    assert len(previous) == 66
    report.write_text(json.dumps(previous))
    assert not any(compare_operators(report, report).values())
    with pytest.raises(AssertionError, match="hex20"):
        compare_operators(report, report, require_current=True)
    report.write_text(json.dumps(values))
    assert not any(compare_operators(report, report, require_current=True).values())
    for name in ("PK1-0.01", "triangle-2-mass_form", "tetrahedron-1-None-K", "hex20-mass", "hex20-stiffness"):
        damaged = values.copy()
        damaged["unrelated"] = damaged.pop(name)
        report.write_text(json.dumps(damaged))
        with pytest.raises(AssertionError, match=name):
            compare_operators(report, report, require_current=True)
    for invalid in (True, "1", None, float("nan"), float("inf")):
        report.write_text(json.dumps({**values, "tet15-force": invalid}))
        with pytest.raises(AssertionError, match="tet15-force"):
            compare_operators(report, report, require_current=True)
    report.write_text('{"tet15-force": 1, "tet15-force": 2}')
    with pytest.raises(ValueError, match="Duplicate"):
        compare_operators(report, report, require_current=True)
