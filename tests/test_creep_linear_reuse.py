# SPDX-License-Identifier: Apache-2.0
"""Independent resource and numerical-refresh gate for solve-local reuse."""
from pathlib import Path
import runpy
from dataclasses import replace
import numpy as np
import pytest

make_step = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/profile_thermal_creep.py"))["make_step"]


def test_one_context_per_public_solve_and_current_values(monkeypatch):
    from agentfem.mechanics import creep
    original = creep.solve_matrix_system
    observations = []
    def observed(matrix, rhs, answer, options, **kwargs):
        observations.append((matrix, kwargs["ksp"], matrix.norm()))
        return original(matrix, rhs, answer, options, **kwargs)
    monkeypatch.setattr(creep, "solve_matrix_system", observed)
    step = make_step(2, 8)
    step.solve(until=1.)
    first = observations.copy()
    assert len(first) > 2
    assert len({id(row[0]) for row in first}) == 1
    assert len({id(row[1]) for row in first}) == 1
    assert np.ptp([row[2] for row in first]) > 0.
    assert all(row[0].handle == row[1].handle == 0 for row in first)
    observations.clear()
    step.solve()
    assert observations and observations[0][0] is not first[0][0]
    assert observations[0][1] is not first[0][1]
    assert all(row[0].handle == row[1].handle == 0 for row in observations)
    reference = make_step(2, 8)
    reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(step.state.creep_strain.values, reference.state.creep_strain.values, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_interruption_destroys_context_and_allows_retry(monkeypatch, failure):
    from agentfem.mechanics import creep
    original = creep.solve_matrix_system
    owned = []
    def interrupted(matrix, rhs, answer, options, **kwargs):
        owned.extend((matrix, kwargs["ksp"], answer))
        raise failure("linear preparation interruption")
    step = make_step(1, 2)
    monkeypatch.setattr(creep, "solve_matrix_system", interrupted)
    with pytest.raises(failure):
        step.solve()
    assert owned and all(obj.handle == 0 for obj in owned)
    assert step._mechanical_solve_active is False
    assert step.accepted_time == 0.
    monkeypatch.setattr(creep, "solve_matrix_system", original)
    step.solve()
    assert step.accepted_time == step.duration


def test_recursive_solve_rejected_without_losing_outer_resources(monkeypatch):
    from agentfem.mechanics import creep
    original = creep.solve_matrix_system
    step = make_step(1, 2)
    def recursive(matrix, rhs, answer, options, **kwargs):
        context = kwargs["ksp"]
        with pytest.raises(RuntimeError, match="recursively"):
            step.solve()
        assert context.handle != 0 and step._mechanical_ksp is context
        return original(matrix, rhs, answer, options, **kwargs)
    monkeypatch.setattr(creep, "solve_matrix_system", recursive)
    step.solve()
    assert step.accepted_time == step.duration


def test_iterative_operator_refresh_matches_direct():
    from agentfem.solvers import LinearSolverOptions
    reference, iterative = make_step(2, 4), make_step(2, 4)
    iterative.solver_options = replace(iterative.solver_options,
        linear_solver=LinearSolverOptions(ksp_type="gmres", pc_type="ilu",
                                         rtol=1e-12, atol=1e-24, max_it=200))
    reference.solve()
    iterative.solve()
    np.testing.assert_allclose(iterative.solution.x.array, reference.solution.x.array,
                               rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(iterative.state.stress.values, reference.state.stress.values,
                               rtol=1e-9, atol=1e-5)
    np.testing.assert_allclose(iterative.temperature.value.x.array,
                               reference.temperature.value.x.array, rtol=1e-12, atol=1e-10)


def test_replaced_options_reconfigure_owned_context(monkeypatch):
    from agentfem.mechanics import creep
    step = make_step(1, 4)
    original = creep.solve_matrix_system
    contexts = []
    def observed(matrix, rhs, answer, options, **kwargs):
        contexts.append(kwargs["ksp"])
        info = original(matrix, rhs, answer, options, **kwargs)
        if len(contexts) == 1:
            step.solver_options = replace(step.solver_options,
                linear_solver=replace(options, rtol=1e-10))
        return info
    monkeypatch.setattr(creep, "solve_matrix_system", observed)
    step.solve()
    assert len(contexts) > 2 and contexts[0] is not contexts[1]
    assert all(context is contexts[1] for context in contexts[1:])
    assert all(context.handle == 0 for context in contexts)


def test_heat_preparation_rebuilds_for_changed_solver_options(monkeypatch):
    from agentfem.mechanics import _creep_heat
    step = make_step(1, 4)
    original = _creep_heat.solvers.prepare_linear_problem
    options = []
    def prepare(*args, **kwargs):
        options.append(kwargs["options"])
        return original(*args, **kwargs)
    monkeypatch.setattr(_creep_heat.solvers, "prepare_linear_problem", prepare)
    def progress(event):
        if event.kind == "increment_converged" and event.increment == 1:
            step.solver_options = replace(step.solver_options,
                linear_solver=replace(step.solver_options.linear_solver, rtol=1e-10))
    step.progress = progress
    step.solve()
    assert len(options) == 2 and options[0] != options[1]
    assert step._heat_coupling._solver is None
    assert step._heat_coupling._prepared_options is None
