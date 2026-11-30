# SPDX-License-Identifier: Apache-2.0
"""A failed factorization is not reusable after an increment cutback."""
from pathlib import Path
import runpy

import pytest


@pytest.mark.parametrize("reason", [-3, -11])
def test_rejected_linear_context_is_destroyed_before_next_attempt(monkeypatch, reason):
    from agentfem import steps
    from agentfem.mechanics import creep
    from agentfem.solvers import LinearSolveInfo
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/profile_thermal_creep.py"))["make_step"]
    step = make_step(1, 4)
    step.incrementation = steps.automatic(initial=.25, minimum=.01, maximum=.25)
    original = creep.solve_matrix_system
    contexts = []

    def solve(matrix, rhs, answer, options, **kwargs):
        context = kwargs["ksp"]
        contexts.append(context)
        if len(contexts) == 1:
            return LinearSolveInfo(reason, 0, float("inf"))
        assert contexts[0].handle == 0
        assert context is not contexts[0]
        return original(matrix, rhs, answer, options, **kwargs)

    monkeypatch.setattr(creep, "solve_matrix_system", solve)
    step.solve()
    assert len(contexts) > 2
    assert step.accepted_time == step.duration
    assert all(context.handle == 0 for context in contexts)
