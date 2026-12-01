# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Creep evaluation ownership and cancellation regression."""

from types import SimpleNamespace
from pathlib import Path
import runpy
import numpy as np
import pytest

from agentfem.mechanics._incremental_runtime import (
    NewtonCorrection, NewtonEvaluation, run_newton_attempt,
)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_reporter_interruption_releases_both_owned_residuals(failure):
    initial, accepted = object(), object()
    released = []
    def interrupted(*args):
        raise failure("interrupted reporter")
    with pytest.raises(failure, match="interrupted reporter"):
        run_newton_attempt(
            SimpleNamespace(absolute_tolerance=1.e-10, relative_tolerance=1.e-8,
                            maximum_iterations=4),
            evaluate=lambda: NewtonEvaluation(None, initial, 2.),
            correct=lambda *_: NewtonCorrection(True, next_evaluation=
                NewtonEvaluation(None, accepted, 1.)),
            release=released.append, on_iteration=interrupted)
    assert released == [initial, accepted]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_correction_interruption_releases_current_residual(failure):
    initial = object()
    released = []
    def interrupted(*args):
        raise failure("interrupted correction")
    with pytest.raises(failure, match="interrupted correction"):
        run_newton_attempt(
            SimpleNamespace(absolute_tolerance=1.e-10, relative_tolerance=1.e-8,
                            maximum_iterations=4),
            evaluate=lambda: NewtonEvaluation(None, initial, 2.),
            correct=interrupted, release=released.append)
    assert released == [initial]


def test_creep_reuses_exact_accepted_trial_without_changing_path(monkeypatch, record_property):
    import json
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/profile_thermal_creep.py"))["make_step"]
    evidence = []
    states = []
    for reuse in (False, True):
        step = make_step(2, 8)
        counts = {"update": 0, "rhs": 0, "accepted_trials": 0}
        update, rhs, search = step.state.update, step._correction_rhs, step._line_search
        def counted_update(*args, counts=counts, update=update, **kwargs):
            counts["update"] += 1
            return update(*args, **kwargs)
        def counted_rhs(*args, counts=counts, rhs=rhs, **kwargs):
            counts["rhs"] += 1
            return rhs(*args, **kwargs)
        def selected_search(*args, search=search, counts=counts, reuse=reuse, **kwargs):
            alpha, trial = search(*args, **kwargs)
            if trial is not None:
                counts["accepted_trials"] += 1
                if not reuse:
                    trial.residual.destroy()
                    trial = None
            return alpha, trial
        monkeypatch.setattr(step.state, "update", counted_update)
        monkeypatch.setattr(step, "_correction_rhs", counted_rhs)
        monkeypatch.setattr(step, "_line_search", selected_search)
        step.solve()
        evidence.append(counts.copy())
        states.append((step.solution.x.array.copy(), step.temperature.value.x.array.copy(),
                       step.state.creep_strain.values.copy(), step.state.stress.values.copy()))
    assert evidence[0]["accepted_trials"] == evidence[1]["accepted_trials"] > 0
    for name in ("update", "rhs"):
        assert evidence[0][name]-evidence[1][name] == evidence[1]["accepted_trials"]
    for actual, expected in zip(states[1], states[0], strict=True):
        np.testing.assert_array_equal(actual, expected)
    record_property("evaluation_counts", json.dumps(evidence))


@pytest.mark.parametrize("mode", [None, "basic", "backtracking"])
def test_line_search_transfers_only_accepted_residuals(mode):
    from agentfem.mechanics.creep import ImplicitCreepStep
    residuals, assigned, rolled_back = [], [], []
    norms = iter((2., .5))
    class Residual:
        def __init__(self):
            self.releases = 0
        def destroy(self):
            self.releases += 1
    def rhs():
        residual = Residual()
        residuals.append(residual)
        return residual, next(norms)
    step = SimpleNamespace(solver_options=SimpleNamespace(line_search=mode,
        minimum_step_length=.1, line_search_reduction=.5), _correction_rhs=rhs,
        state=SimpleNamespace(rollback=lambda: rolled_back.append(True)))
    alpha, accepted = ImplicitCreepStep._line_search(step, None, None, 1.,
        assign_trial=lambda base, direction, value: assigned.append(value),
        update_response=lambda: {"state":"candidate"})
    if mode != "backtracking":
        assert alpha == 1. and accepted is None and residuals == []
    else:
        assert alpha == .5 and accepted.residual_norm == .5
        assert [r.releases for r in residuals] == [1, 0]
        accepted.residual.destroy()
        assert [r.releases for r in residuals] == [1, 1]
    assert rolled_back == []


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("phase", ["linear_solve", "residual_lifting"])
def test_real_backend_resources_are_released_on_interruption(failure, phase, monkeypatch):
    from agentfem.mechanics import creep as implementation
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/profile_thermal_creep.py"))["make_step"]
    step = make_step(1, 2)
    before = step.solution.x.array.copy()
    objects = []
    def interrupted(*args, **kwargs):
        if phase == "linear_solve":
            objects.extend((args[0], args[2]))
        else:
            objects.append(args[0])
        raise failure("injected backend interruption")
    owner, attribute = ((implementation, "solve_matrix_system") if phase == "linear_solve"
                         else (implementation.fem_petsc, "apply_lifting"))
    monkeypatch.setattr(owner, attribute, interrupted)
    with pytest.raises(failure):
        step.solve()
    assert objects and all(value.handle == 0 for value in objects)
    np.testing.assert_array_equal(step.solution.x.array, before)
    assert step.accepted_time == 0.
    assert step.energy_history == []


@pytest.mark.parametrize("local_failure", [False, True])
def test_exhausted_backtracking_releases_and_restores(local_failure):
    from agentfem.mechanics.creep import ImplicitCreepStep
    assigned, released, rolled_back = [], [], []
    def update():
        if local_failure:
            raise RuntimeError("local integration rejected")
        return {"trial": True}
    def rhs():
        return SimpleNamespace(destroy=lambda: released.append(True)), 2.
    step = SimpleNamespace(solver_options=SimpleNamespace(line_search="backtracking",
        minimum_step_length=.25, line_search_reduction=.5), _correction_rhs=rhs,
        state=SimpleNamespace(rollback=lambda: rolled_back.append(True)))
    alpha, accepted = ImplicitCreepStep._line_search(step, None, None, 1.,
        assign_trial=lambda base, direction, value: assigned.append(value),
        update_response=update)
    assert alpha == 0. and accepted is None
    assert assigned == [1., .5, .25, 0.]
    assert released == ([] if local_failure else [True]*3)
    assert rolled_back == [True]
