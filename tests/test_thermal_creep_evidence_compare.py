# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Evidence comparison must not pass empty histories or relax existing gates."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

compare = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                            "tools/compare_thermal_creep_paths.py"))["compare"]


def pair(tmp_path, *, field=None, delta=0., empty=None):
    paths = []
    for name in ("baseline", "candidate"):
        path = tmp_path / f"{name}.json"
        row = dict(start_time=0., end_time=1., converged=True, increment=1,
                   attempt=1, iterations=1, residual_norm=0.)
        record = dict(cells=1, increments=1, kernel_sha256={},
                      heat_history=[{"time": 1.}], energy_history=[{"time": 1.}],
                      accepted_increments=[row])
        if empty:
            record[empty] = []
        path.write_text(json.dumps(record))
        arrays = {f"{key}_0": np.array([400. if key == "temperature" else 1.])
                  for key in ("u", "temperature", "stress", "tangent", "creep", "ceeq")}
        if name == "candidate" and field:
            arrays[f"{field}_0"] += delta
        np.savez(path.with_suffix(".npz"), **arrays)
        paths.append(path)
    return paths


def test_identical_complete_evidence_passes(tmp_path):
    result = compare(*pair(tmp_path), strict_state=True)
    assert result["passed"] and result["strict_state"]["passed"]


def test_additional_gate_preserves_absolute_temperature_bound(tmp_path):
    with pytest.raises(AssertionError):
        compare(*pair(tmp_path, field="temperature", delta=2.e-8), strict_state=True)


def test_additional_displacement_gate_is_enforced(tmp_path):
    paths = pair(tmp_path, field="u", delta=5.e-10)
    assert compare(*paths)["passed"]
    with pytest.raises(AssertionError):
        compare(*paths, strict_state=True)


@pytest.mark.parametrize("empty", ["heat_history", "energy_history", "accepted_increments"])
def test_empty_histories_cannot_pass(tmp_path, empty):
    with pytest.raises(AssertionError):
        compare(*pair(tmp_path, empty=empty), strict_state=True)


def test_matching_nan_arrays_cannot_pass(tmp_path):
    paths = pair(tmp_path)
    for path in paths:
        with np.load(path.with_suffix(".npz")) as source:
            arrays = {key: source[key] for key in source.files}
        arrays["u_0"][:] = np.nan
        np.savez(path.with_suffix(".npz"), **arrays)
    with pytest.raises(AssertionError):
        compare(*paths, strict_state=True)


def test_matching_unconverged_records_cannot_pass(tmp_path):
    paths = pair(tmp_path)
    for path in paths:
        record = json.loads(path.read_text())
        record["accepted_increments"][0]["converged"] = False
        path.write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        compare(*paths, strict_state=True)


def test_scalar_broadcast_cannot_hide_missing_field_shape(tmp_path):
    paths = pair(tmp_path)
    candidate = paths[1].with_suffix(".npz")
    with np.load(candidate) as source:
        arrays = {key: source[key] for key in source.files}
    arrays["u_0"] = np.array(1.)
    np.savez(candidate, **arrays)
    with pytest.raises(AssertionError):
        compare(*paths, strict_state=True)
