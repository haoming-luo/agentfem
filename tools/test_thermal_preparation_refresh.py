# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Isolated admission probe for existing PreparedLinearProblem.refresh_matrix."""
from pathlib import Path
import runpy
import numpy as np
import pytest

make_step = runpy.run_path(str(Path(__file__).with_name("profile_thermal_creep.py")))["make_step"]


@pytest.mark.parametrize("windows", [7, 11])
def test_changed_dt_reuses_preparation_with_identical_state(windows, monkeypatch):
    from agentfem.mechanics import _creep_heat
    original = _creep_heat.solvers.prepare_linear_problem
    prepared, states = [], []
    def prepare(*args, **kwargs):
        solver = original(*args, **kwargs)
        prepared.append(solver)
        return solver
    monkeypatch.setattr(_creep_heat.solvers, "prepare_linear_problem", prepare)
    step = make_step(2, windows)
    step.solve()
    assert len(prepared) == 1 and prepared[0].closed
    assert prepared[0].matrix_assembly_count > 1
    state = (step.solution.x.array.copy(), step.state.creep_strain.values.copy(),
             step.temperature.value.x.array.copy(), step.state.stress.values.copy())
    reference = make_step(2, windows)
    for time in np.linspace(0., 2., windows+1)[1:]:
        reference.solve(until=float(time))
    for actual, expected in zip(state,(reference.solution.x.array,
        reference.state.creep_strain.values,reference.temperature.value.x.array,
        reference.state.stress.values),strict=True):
        np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-7)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_failed_refresh_closes_and_restores_last_accepted_window(monkeypatch, failure):
    from agentfem import solvers
    step = make_step(1,7)
    saved = {}
    def observe(event):
        if event.kind == "increment_converged":
            saved.update(time=step.accepted_time, u=step.solution.x.array.copy(),
                temperature=step.temperature.value.x.array.copy(),
                creep=step.state.creep_strain.values.copy())
    step.progress = observe
    original = solvers.PreparedLinearProblem.refresh_matrix
    owned = []
    def failed(solver):
        owned.append(solver)
        raise failure("injected heat refresh failure")
    with monkeypatch.context() as patch:
        patch.setattr(solvers.PreparedLinearProblem,"refresh_matrix",failed)
        with pytest.raises(failure):
            step.solve()
    assert owned and all(solver.closed for solver in owned)
    assert step.accepted_time == saved["time"]
    np.testing.assert_array_equal(step.solution.x.array,saved["u"])
    np.testing.assert_array_equal(step.temperature.value.x.array,saved["temperature"])
    np.testing.assert_array_equal(step.state.creep_strain.values,saved["creep"])
    step.progress = False
    step.solve()
    assert step.accepted_time == step.duration
