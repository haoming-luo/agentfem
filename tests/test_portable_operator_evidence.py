# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Audit installed reports without loading a candidate solver or extension."""
from hashlib import sha256
import json

import pytest

from tools.verify_portable_results import compare_catalogs, compare_operators


def test_form_pack_comparison_uses_physical_keys_not_platform_names(tmp_path):
    a, b = tmp_path / "mac", tmp_path / "windows"
    for root, suffix in ((a, ".so"), (b, ".pyd")):
        root.mkdir()
        raw = root.name.encode()
        (root / ("kernel" + suffix)).write_bytes(raw)
        manifest = {
            "runtime": {"machine": root.name, "platform": root.name, "extension": suffix,
                        "scalar": "float64"},
            "groups": {"first": ["elastic"], "second": ["elastic"]},
            "forms": {"elastic": {"module": "kernel", "sha256": sha256(raw).hexdigest()}},
        }
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
    counts = compare_catalogs(a, b)
    assert counts["references"] == 2 and counts["unique_keys"] == 1
    (b / "kernel.pyd").write_bytes(b"corrupted")
    with pytest.raises(AssertionError):
        compare_catalogs(a, b)
    (b / "kernel.pyd").write_bytes(raw)
    manifest["groups"]["second"] = ["unknown"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError):
        compare_catalogs(a, b)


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
    values = {**{str(i): 0. for i in range(28)}, "tet15-stiffness": 1440., "tet15-force": -28.8}
    a.write_text(json.dumps(values))
    assert not any(compare_operators(a, a).values())
    for key, wrong in (("0", 1.1e-12), ("tet15-force", 28.8), ("tet15-stiffness", None)):
        changed = dict(values)
        if wrong is None:
            del changed[key]
        else:
            changed[key] = wrong
        b.write_text(json.dumps(changed))
        with pytest.raises(AssertionError):
            compare_operators(a, b)
