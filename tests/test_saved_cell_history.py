# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check saved samples independently of the time integration history."""
import json

import numpy as np
import pytest

from agentfem import cli, project, results
from test_project_execution import context
from test_response_material_step import make_step


def run_clock(root, *, storage, until=None, restart=None):
    run = context(root)
    step = make_step(steps=7)
    series = results.AcceptedResponseSeries(
        run.artifact("clock.xdmf"), state_fields={"age": ("clock", None)},
        units={"age": "s", "time": "s"}, storage="frame_files")
    report = project.execute_step(
        step, context=run, frames=series,
        policy=project.RunPolicy(field_intervals=3, history_storage=storage,
                                 until_step=until, restart=restart))
    return run, report


def test_saved_cells_use_frame_times_and_existing_compare(tmp_path, capsys):
    import h5py

    ref, _ = run_clock(tmp_path/"ref", storage="inline")
    other, _ = run_clock(tmp_path/"other", storage="npz")
    capsys.readouterr()
    assert cli.main(["show", str(other.manifest_path), "--summary", "--json"]) == 0
    view = json.loads(capsys.readouterr().out)["saved_cell_scalars"]
    assert view["frames"] == 4
    assert view["time_unit"] == "s"
    age = view["fields"]["age"]
    assert age["first_positive"]["status"] == "observed"
    np.testing.assert_allclose(age["first_positive"]["bracket"], [0., .0003])
    assert age["cells"] == age["last_positive_cells"] == 1
    assert age["peak_max"] == pytest.approx(.0007)
    curves = {h.name: h for h in results.read_histories(other.manifest_path)}
    curve = curves["cells.age.max"]
    np.testing.assert_equal(curves["cells.age.positive_volume_fraction"].values, [0., 1., 1., 1.])
    np.testing.assert_equal(curves["cells.age.volume_mean"].values, curve.values)
    assert curve.unit == "s"
    np.testing.assert_allclose(curve.abscissa, [0., .0003, .0005, .0007])
    files = sorted(other.artifact("clock-data").glob("frame-*.h5"))
    assert len(files) == len(curve.values)
    for i, file in enumerate(files):
        with h5py.File(file) as frame:
            data = frame[f"Frames/{i:04d}/Cell/age"][:]
            assert curve.values[i] == data.max()
            assert curves["cells.age.positive_cells"].values[i] == np.count_nonzero(data > 0.)
    assert cli.main(["compare", str(ref.manifest_path), str(other.manifest_path),
                     "--history", "cells.age.max", "--history", "cells.age.positive_cells",
                     "--atol", "0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "within_tolerance"
    from agentfem._task_discovery import task_record

    snippet = task_record("质量缩放")["matches"][0]["snippet"]
    namespace = dict(manifest_path=other.manifest_path, field_name="age", threshold=.00045)
    exec(compile(snippet, "<installed-task>", "exec"), namespace)
    event = namespace["event"]
    assert event.observed and event.localization == "sample"
    assert event.bracket == pytest.approx((.0003, .0005))
    assert event.coordinate_unit == "s"


def test_resumed_segment_does_not_claim_new_onset(tmp_path):
    partial, report = run_clock(tmp_path/"a", until=4, storage="inline")
    last = json.loads(partial.artifact("clock.json").read_text())["stations"][-1]
    assert last["scalar_cells"]["age"]["positive_cells"] == 1
    resumed, _ = run_clock(tmp_path/"b", storage="inline", restart=report["artifacts"]["checkpoint"])
    saved = json.loads(resumed.manifest_path.read_text())["metadata"]["saved_cell_scalars"]
    assert saved["time_range"] == pytest.approx([.0004, .0007])
    assert saved["fields"]["age"]["first_positive"] == {"status": "left_censored", "bracket": None}


def test_signed_state_and_existing_history_are_not_reinterpreted():
    from agentfem.results._cell_history import register_saved_scalars

    result = results.SimulationResult("sample")
    prior = result.add_history("cells.alpha.max", [1.], [42.], unit="Pa")
    rows = [{"time": float(i), "scalar_cells": {"alpha": {
        "min": -4., "max": top, "positive_cells": 0, "cells": 7}}}
            for i, top in enumerate((-1., 0.))]
    register_saved_scalars(result, rows, {})
    info = result.metadata["saved_cell_scalars"]["fields"]["alpha"]
    assert info["first_positive"] == {"status": "right_censored", "bracket": None}
    assert "max" not in info["histories"]
    assert result.histories["cells.alpha.max"] is prior
    assert result.histories["cells.alpha.min"].unit is None
    assert "cells.alpha.volume_mean" not in result.histories


def test_nonuniform_reference_volume_not_count_or_numerical_mass():
    from agentfem.results._cell_history import scalar_sample

    values = np.array([0., .9, .1])
    volumes = np.array([7., 1., 2.])
    sample = scalar_sample(values, volumes)
    assert sample["positive_cells"] == 2
    assert sample["positive_volume_fraction"] == pytest.approx(.3)
    assert sample["volume_mean"] == pytest.approx(.11)
    assert scalar_sample(values[::-1], volumes[::-1]) == pytest.approx(sample)
    for invalid in ([1.], [0., 1., 2.], [1., np.nan, 2.]):
        with pytest.raises(ValueError, match="AFM-EXPORT-VOLUME"):
            scalar_sample(values, invalid)
