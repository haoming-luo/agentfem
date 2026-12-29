# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Adaptive histories retain both endpoints and every required load station."""
from pathlib import Path
import runpy

import numpy as np
import pytest

module = runpy.run_path(str(Path(__file__).parents[1] / "validation/portability/compare_stations.py"))
shared = module["shared"]
compare = module["compare_frames"]


def frame(t, u):
    return {"time": t, "points": np.zeros((1, 3)), "Node/U": np.asarray([u])}


def test_no_index_pairing_or_interpolation():
    a = [frame(0., 0.), frame(.25, 9.), frame(.5, 2.), frame(1., 1.)]
    b = [frame(0., 0.), frame(.5+1.e-16, 2.5), frame(1., 1.)]
    result = compare(a, b, [.5])
    assert result["stations"] == [0., .5, 1.] and not result["identical_grid"]
    assert result["max_absolute_difference"]["Node/U"] == .5
    with pytest.raises(ValueError, match="Missing shared"):
        compare(a, b, [.25])
    a[1]["Node/U"][0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(a, b)


@pytest.mark.parametrize("bad", [[.1, 1.], [0., .9], [0., .5, .5, 1.], [0., np.nan, 1.], []])
def test_invalid_times(bad):
    with pytest.raises(ValueError):
        shared([0., .5, 1.], bad)


def test_adaptive_checkpoint_roles_and_digests(tmp_path):
    import json

    pytest.importorskip("dolfinx")
    from agentfem.checkpointing import checkpoint_file_record
    verify = runpy.run_path(str(Path(__file__).parents[1] /
                                "validation/portability/verify_shell_checkpoints.py"))["verify"]
    a, b = tmp_path / "a", tmp_path / "b"
    for i, folder in enumerate([a, b]):
        run = folder / "outputs/run"
        run.mkdir(parents=True)
        (run / "result.json").write_text("{}")
        for name in ("state", "layers", "surface"):
            (run / (name + ".npz")).write_bytes(bytes([i]))
        record = dict(schema="flat-plastic-shell.spatial.v1", time=1., increment=i + 1,
                      bundle={"record": checkpoint_file_record(run / "state.npz")},
                      section=checkpoint_file_record(run / "layers.npz"),
                      spatial_contact={"pairs": {"tool": {"file": checkpoint_file_record(run / "surface.npz")}}})
        (run / "peak.json").write_text(json.dumps(record))
    assert verify(a, b) == {"stations": 1, "payloads": 3}
    surface = b / "outputs/run/surface.npz"
    surface.write_bytes(bytes([0]))
    with pytest.raises(ValueError, match="checksum"):
        verify(a, b)
    surface.unlink()
    with pytest.raises(FileNotFoundError):
        verify(a, b)


def test_reference_coordinate_roundoff_and_topology():
    a, b = frame(0., 1.), frame(0., 1.)
    a["Triangle"] = np.array([0, 1, 2])
    b["Triangle"] = a["Triangle"].copy()
    b["points"][0, 0] += np.finfo(float).eps
    assert compare([a], [b])["identical_grid"]
    b["points"][0, 0] = 1.e-9
    with pytest.raises(AssertionError):
        compare([a], [b])
    b["points"][:] = 0.
    b["Triangle"][0] = 3
    with pytest.raises(AssertionError):
        compare([a], [b])


def test_continuation_requires_declared_start_and_preserves_full_history_scope():
    a = [frame(t, t) for t in (0., .25, .5, .75, 1.)]
    with pytest.raises(ValueError, match="endpoints"):
        compare(a, a[2:])
    for start in (.25, np.nan, .6):
        with pytest.raises(ValueError, match="endpoints"):
            compare(a, a[2:], first_returned=start)
    for tail in (a[2:-1], [frame(.5, .5), frame(.5, .5), a[-1]]):
        with pytest.raises(ValueError):
            compare(a, tail, first_returned=.5)
    exact = compare(a, a[2:], first_returned=.5, check_fields=True)
    assert exact["identical_suffix"] and not exact["identical_grid"]
    assert exact["first_reference_index"] == 2 and exact["fields_checked"]
    other = [a[2], frame(.8, 1.), a[-1]]
    partial = compare(a, other, first_returned=.5, check_fields=True)
    assert partial["stations"] == [.5, 1.] and not partial["identical_suffix"]
    with pytest.raises(ValueError, match="Missing shared"):
        compare(a, other, [.75], first_returned=.5)
    with pytest.raises(ValueError, match="exceeds"):
        compare(a, [a[2], frame(.75, .8), a[-1]], first_returned=.5, check_fields=True)
