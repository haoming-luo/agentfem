# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A committed increment with a failed observer is not a complete result."""

import pytest

from agentfem import results
from test_transient_restart import _dynamic_step


@pytest.mark.parametrize("source,index", [
    ("history", 2), ("history", 4), ("stop_when", 2), ("on_frame", 3),
])
def test_failed_observation_cannot_be_skipped_or_replayed(tmp_path, source, index):
    calls = []
    error = OSError("one-off recording error")

    def observe(which, station):
        calls.append((which, station))
        if (which, station) == (source, index) and calls.count((which, station)) == 1:
            raise error

    def measure(step, time):
        observe("history", step.completed_steps)
        return {"signal": step.completed_steps}

    def stop(info):
        observe("stop_when", info.index)
        return source == "on_frame" and info.index == 3  # unscheduled terminal frame

    def solve(step, filename):
        step.save_every = 2
        return step.solve_result(
            history=results.history_group(measure, units={"signal": "1"}),
            stop_when=stop, on_frame=lambda info: observe("on_frame", info.index),
            output=tmp_path / filename,
        )

    failed = _dynamic_step(implicit=False)
    with pytest.raises(OSError) as original:
        solve(failed, "interrupted.xdmf")
    assert original.value is error
    assert failed.completed_steps == index
    previous = calls.copy()
    for retry in (failed.solve_result, failed.run, failed.solve):
        with pytest.raises(RuntimeError, match="observation"):
            retry()
    with pytest.raises(RuntimeError, match="observation"):
        failed.save_checkpoint(tmp_path / "incomplete")
    assert calls == previous and failed.completed_steps == index

    fresh = _dynamic_step(implicit=False)
    result = solve(fresh, "fresh.xdmf")
    end = 3 if source == "on_frame" else fresh.steps
    assert list(result.histories["signal"].values) == list(range(end + 1))
    assert result.metadata["field_output"]["frame_times"][-1] == end * fresh.dt
