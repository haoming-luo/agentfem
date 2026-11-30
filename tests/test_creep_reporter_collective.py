# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Rank-local callback rejection must not strand peers in the next assembly."""
from pathlib import Path
from types import SimpleNamespace
import runpy

import numpy as np
import pytest
from mpi4py import MPI
from agentfem.mechanics.creep import ImplicitCreepStep


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_reporter_failure_is_collective_without_entering_next_assembly(failure):
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("requires two ranks")
    def reporter(event):
        if MPI.COMM_WORLD.rank == 0:
            raise failure("injected progress failure")
    step = SimpleNamespace(state=SimpleNamespace(domain=SimpleNamespace(comm=MPI.COMM_WORLD)),
                           _update_solve_info=lambda: None)
    caught = None
    try:
        ImplicitCreepStep._emit(step, reporter, None)
    except BaseException as error:
        caught = type(error).__name__
    outcomes = MPI.COMM_WORLD.allgather(caught)
    assert outcomes == [failure.__name__, "RuntimeError"]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_newton_reporter_failure_rolls_back_and_can_resume(failure):
    if MPI.COMM_WORLD.size != 2:
        pytest.skip("requires two ranks")
    helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                "tests/test_parallel_inelastic.py"))
    model, u = helpers["_model_with_regions"](creep=True)
    step = helpers["_distributed_step"](model, u, creep=True)
    step.solve(until=.05)
    saved_u = step.solution.x.array.copy()
    saved_state = step.state.snapshot()
    saved_energy = [item.as_dict() for item in step.energy_history]
    def reporter(event):
        if event.kind == "iteration" and MPI.COMM_WORLD.rank == 0:
            raise failure("injected progress failure")
    step.progress = reporter
    expected = failure if MPI.COMM_WORLD.rank == 0 else RuntimeError
    with pytest.raises(expected, match="progress failure"):
        step.solve()
    assert step.accepted_time == .05
    np.testing.assert_array_equal(step.solution.x.array, saved_u)
    for key, value in saved_state.items():
        np.testing.assert_array_equal(step.state.snapshot()[key], value)
    assert [item.as_dict() for item in step.energy_history] == saved_energy
    step.progress = False
    step.solve()
    assert step.accepted_time == .1
