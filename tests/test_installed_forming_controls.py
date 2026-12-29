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


def test_sites_not_values_determine_alignment(press, tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    xyz = np.eye(3)
    u = np.arange(9).reshape(3, 3)
    np.savez(a, peak_U=u, peak_U_sites=xyz, peak_UR=u, peak_UR_sites=xyz)
    required = ("peak_U", "peak_U_sites", "peak_UR", "peak_UR_sites")
    np.savez(b, peak_U=u[::-1], peak_U_sites=xyz[::-1], peak_UR=u, peak_UR_sites=xyz)
    press.compare(a, b, required=required)
    for bad in (xyz, xyz[::-1]+1.e-8, np.zeros_like(xyz)):
        np.savez(b, peak_U=u[::-1], peak_U_sites=bad, peak_UR=u, peak_UR_sites=xyz)
        with pytest.raises(AssertionError):
            press.compare(a, b, required=required)


def test_compare_requires_all_layers_and_each_tool_work(press, tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    data = {f"{phase}_{key}": np.ones((1, 3)) for phase in ("peak", "free")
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


def test_public_gauges_have_units_and_complete_stroke(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from compare_forming_runs import forming_observables

    rows = [dict(name=k, unit="mm", value=v)
            for k, v in (("stroke", 40.), ("Dx", 29.), ("Dy", 29.), ("Dd", 17.58))]
    record = {"quantity_records": rows}
    # A correct comparison must retain an out-of-envelope experiment.
    assert forming_observables(record, cup=True)["Dd"] == 17.58
    for change in ({"unit": "m"}, {"value": 15.}, {"name": "Dx"}):
        bad = [{**rows[0], **change}, *rows[1:]]
        with pytest.raises(AssertionError):
            forming_observables({"quantity_records": bad}, cup=True)
    with pytest.raises(AssertionError):
        forming_observables({"quantity_records": rows[:-1]}, cup=True)


def test_equal_tool_forces_do_not_prove_equal_contact(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from compare_forming_runs import check_tool

    resultant = dict(source="shell_active_reference_area", measure=8., force=[0., 0., -9.],
                     moment=[0., 0., 0.], about=[0., 0., 0.])
    ref = dict(resultant=resultant, translation=[0., 0., 1.], work=7., max_pressure=2.,
               sliding_points=3, max_penetration=.002, friction_dissipation=.1, separation_release=0.)

    def check(key, a, b):
        np.testing.assert_array_equal(a, b, err_msg=key)

    check_tool("holder", ref, ref, check)
    for change in ({"sliding_points": 2}, {"max_penetration": .003}, {"separation_release": .1},
                   {"resultant": {**resultant, "measure": 9.}},
                   {"resultant": {**resultant, "about": [1., 0., 0.]}}):
        with pytest.raises(AssertionError):
            check_tool("holder", ref, {**ref, **change}, check)
