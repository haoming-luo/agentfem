# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Deck and saved-field checks do not require a Cast3M installation."""
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np
import pytest

from validation.cast3m import check_patch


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
