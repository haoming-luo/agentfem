# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""An interrupted serial affine trial must be safe to resume."""

from unittest.mock import Mock

import numpy as np
import pytest

from agentfem import solvers
from test_finite_strain_j2_periodic import (
    _periodic_j2_contact_step,
    _periodic_j2_step,
    _periodic_tool_motion,
)


@pytest.mark.parametrize(
    "stage, contact", [("equilibrium", False), ("acceptance", False), ("acceptance", True)]
)
def test_second_trial_exception_preserves_first_acceptance_and_retry(monkeypatch, stage, contact):
    def make_step():
        if contact:
            return _periodic_j2_contact_step(motion=_periodic_tool_motion())[2]
        return _periodic_j2_step()

    step = make_step()
    first = 1 / 3 if contact else 0.25
    reference = make_step()
    reference.solve(until=first)
    error = RuntimeError(f"injected failure during {stage}")
    matrices = []
    solve = solvers.solve_serial_affine_equilibrium
    check = step.acceptance_check
    transaction = step.state_transaction
    restore = Mock(wraps=transaction.restore_accepted_boundary)

    def equilibrium(*args, **kwargs):
        matrices.append(args[4])
        result = solve(*args, **kwargs)
        if stage == "equilibrium" and kwargs["increment_number"] == 2:
            raise error
        return result

    def accept():
        if stage == "acceptance" and transaction.accepted_factor == first:
            raise error
        return check()

    with monkeypatch.context() as patch:
        patch.setattr(solvers, "solve_serial_affine_equilibrium", equilibrium)
        patch.setattr(step, "acceptance_check", accept)
        patch.setattr(transaction, "restore_accepted_boundary", restore)
        with pytest.raises(RuntimeError) as caught:
            step.solve()

    assert caught.value is error
    assert len(matrices) == 2 and all(not matrix for matrix in matrices)
    restore.assert_called_once()
    assert step.accepted_load_factor == transaction.accepted_factor == first
    assert [item.load_factor for item in step.accepted_increments] == [first]
    assert step.attempted_increments == step.accepted_increments
    if contact:
        assert step.contact_provider.motion_factor.value == pytest.approx(first)
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, atol=1.e-11)
    np.testing.assert_array_equal(transaction.accepted_solution.x.array, step.solution.x.array)
    state = step.response.state
    expected = reference.response.state.committed_state_vectors()
    np.testing.assert_allclose(state.committed_state_vectors(), expected, atol=1.e-11)
    np.testing.assert_allclose(state.trial_state_vectors(), expected, atol=1.e-11)

    step.solve()
    reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, atol=1.e-10)
    np.testing.assert_allclose(
        state.committed_state_vectors(), reference.response.state.committed_state_vectors(),
        atol=1.e-10,
    )


def test_matrix_cleanup_error_does_not_replace_original_interruption(monkeypatch):
    step = _periodic_j2_step()
    before = step.solution.x.array.copy()
    matrix = Mock()
    matrix.destroy.side_effect = RuntimeError("release failed")
    interruption = KeyboardInterrupt()
    monkeypatch.setattr(type(step.constraint.reduction()), "matrix", lambda *_: matrix)
    monkeypatch.setattr(solvers, "solve_serial_affine_equilibrium", Mock(side_effect=interruption))

    with pytest.raises(KeyboardInterrupt) as caught:
        step.solve()

    assert caught.value is interruption
    assert any("release failed" in note for note in caught.value.__notes__)
    matrix.destroy.assert_called_once_with()
    np.testing.assert_array_equal(step.solution.x.array, before)
    assert step.accepted_load_factor == 0.0
