# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Cross-host checks must not certify incomplete pairs or mixed-unit errors."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def press(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import verify_spatial_path
    return verify_spatial_path


def test_frozen_press_contains_both_accepted_histories(press):
    for phase, count in (("peak", 42), ("free", 96)):
        times = press.common_endpoints(["--frozen"], phase)
        assert len(times) == count and times[-1] == 1.
        assert times[0] > 0 and np.all(np.diff(times) > 0.)
    assert press.common_endpoints(["--frozen"], "peak")[:3] == [.025, .037500000000000006, .05]


def test_replay_rejects_a_different_case(press, tmp_path, monkeypatch):
    import shutil

    case = tmp_path / "examples/spatial_shell_press/case.py"
    case.parent.mkdir(parents=True)
    case.write_bytes(b"changed model")
    name = "docs/reference/windows_native_056/press_stations.json"
    (tmp_path / name).parent.mkdir(parents=True)
    shutil.copyfile(press.ROOT / name, tmp_path / name)
    monkeypatch.setattr(press, "ROOT", tmp_path)
    with pytest.raises(AssertionError):
        press.common_endpoints(["--frozen"], "peak")


def test_compare_requires_all_layers_and_each_tool_work(press, tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    data = {f"{phase}_{key}": np.ones(1) for phase in ("peak", "free")
            for key in press.SHELL_FIELDS}
    for phase, time in (("peak", 1.), ("free", 2.)):
        path = np.zeros((1, 22))
        path[0, 0], path[0, 4] = time, 1.e6
        data[f"{phase}_path"] = path
    np.savez(a, **data)
    press.compare_press(a, a)
    data["free_path"][0, -1] = 1.e-7  # lost in a norm scaled by the punch moment
    np.savez(b, **data)
    with pytest.raises(AssertionError):
        press.compare_press(a, b)
    del data["free_layer_3_plastic_deformation_gradient"]
    np.savez(b, **data)
    with pytest.raises(AssertionError):
        press.compare_press(b, b)
