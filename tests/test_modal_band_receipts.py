# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Frequency-window parity cannot replace a mode or move a beam target."""

import json
from pathlib import Path

import numpy as np
import pytest

from validation.portability.verify_brick_modes import _tip_families, compare


@pytest.fixture
def receipt():
    path = Path(__file__).resolve().parents[1] / "validation/cast3m/evidence/2026-12-30/mixed-plane-installed.json"
    return json.loads(path.read_text(encoding="utf-8"))["dyna8_macos"]


def test_old_and_new_receipts_and_cross_path_spread(receipt, tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(receipt))
    receipt["tip_families"] = "YZYTZXYTZ"
    new.write_text(json.dumps(receipt))
    compare([old, new])
    # Both pass against the independent Ritz solution; the pair still disagrees.
    f = receipt["spectrum_hz"][-1]
    for path, delta in ((old, -8e-10), (new, 8e-10)):
        receipt["spectrum_hz"][-1] = f * (1 + delta)
        path.write_text(json.dumps(receipt))
    with pytest.raises(AssertionError, match="spectrum_hz"):
        compare([old, new])


@pytest.mark.parametrize("key, index, value, message", [
    ("theory_hz", 4, 130., "beam targets"),
    ("selected_hz", 4, 90.1161223476009, "lowest poles"),
    ("bands_hz", 1, [51.02866234233915, 65.70212406381432], "candidates"),
    ("bands_hz", 1, [51.02866234233915, 65.70212406381432, 91.], "candidates"),
    ("spectrum_hz", 8, 218., "solid modes"),
    ("spectrum_hz", 0, float("inf"), "solid modes"),
    ("relative_errors", 5, 0., "theoretical errors"),
    ("relative_errors", 1, float("nan"), "theoretical errors"),
    ("theory_passed", 4, True, "theoretical verdict"),
    ("theory_passed", 0, 1, "theoretical verdict"),
    ("tip_families", None, "YZYTXZYTZ", "tip modes"),
    ("max_residual", None, float("nan"), "residual"),
])
def test_identically_corrupted_reports_do_not_pass(receipt, tmp_path, key, index, value, message):
    if index is None:
        receipt[key] = value
    else:
        receipt[key][index] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(AssertionError, match=message):
        compare([path, path])


def test_tip_modes_ignore_origin_scale_and_eigenvector_sign():
    yz = np.array([[-1, -2], [1, -2], [1, 2], [-1, 2]])
    tip = np.zeros((4, 3, 4))
    tip[:, :, :3] = np.diag([-1., .01, -40.])
    tip[:, 1:, 3] = yz[:, ::-1] * [3., -3.]
    assert _tip_families(yz + 12, tip) == "XYZT"
    tip[:, :, 3] = 0.
    with pytest.raises(AssertionError, match="Unresolved"):
        _tip_families(yz, tip)
