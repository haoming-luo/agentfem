# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""One local acceptance decision must not split a distributed affine J2 path."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import steps
from portable_affine_j2_periodic_driver import _step

pytest.importorskip("dolfinx_mpc")
comm = MPI.COMM_WORLD
pytestmark = pytest.mark.skipif(comm.size < 2, reason="Requires multiple MPI ranks")


@pytest.mark.parametrize("decision", ["all_accept", "cutback", "exception", "reporter"])
def test_affine_rank_decision(decision):
    # Match the accepted stations, not the original trial size: plasticity is path dependent.
    stations = (0.5, 0.75, 1.0) if decision == "cutback" else (0.5, 1.0)
    reference, _, _ = _step(comm, two_phase=True)
    reference.incrementation = steps.at(*stations)
    reference.solve()

    step, _, _ = _step(comm, two_phase=True)
    step.incrementation = steps.automatic(
        initial=0.5, maximum=0.5, minimum=0.25, cutback_factor=0.5, slow_iterations=21
    )
    step.solve(until=0.5)
    state = step.response.state
    accepted_u = step.solution.x.array.copy()
    accepted_state = state.committed_state_vectors().copy()

    def at_half_load():
        return (
            step.accepted_load_factor == step.state_transaction.accepted_factor == 0.5
            and [i.load_factor for i in step.accepted_increments] == [0.5]
            and step.attempted_increments == step.accepted_increments
            and np.array_equal(step.solution.x.array, accepted_u)
            and np.array_equal(step.state_transaction.accepted_solution.x.array, accepted_u)
            and np.array_equal(state.committed_state_vectors(), accepted_state)
            and np.allclose(state.trial_state_vectors(), accepted_state, rtol=0, atol=1.e-10)
        )

    assert all(comm.allgather(at_half_load()))
    check = step.acceptance_check
    error = ValueError("rank-local J2 veto")
    cutbacks = []

    def decide():
        checks = check()
        if comm.rank == comm.size - 1 and not cutbacks:
            if decision == "exception":
                raise error
            if decision == "cutback":
                return dict(checks, accepted=False, message=str(error))
        return checks

    def observe(event):
        if decision == "reporter" and event.kind == "iteration" and comm.rank == 0:
            raise error
        if event.kind == "increment_cutback":
            # Record locally, without raising or entering a collective during a callback.
            cutbacks.append((event.target_factor, event.next_increment, at_half_load()))

    step.progress = observe if decision != "reporter" or comm.rank == 0 else None
    step.acceptance_check = decide
    if decision in ("exception", "reporter"):
        rejected = False
        try:
            step.solve()
        except (RuntimeError, ValueError) as exc:
            rejected = str(error) in str(exc) and (isinstance(exc, RuntimeError) or exc is error)
        assert all(comm.allgather(rejected and at_half_load()))
        step.acceptance_check = check
        step.progress = None
    step.solve()

    expected = [(1.0, 0.25, True)] if decision == "cutback" else []
    assert comm.allgather(cutbacks) == [expected] * comm.size
    assert tuple(i.load_factor for i in step.accepted_increments) == stations
    attempts = [(i.load_factor, i.converged) for i in step.attempted_increments]
    expected_attempts = [(f, True) for f in stations]
    if decision == "cutback":
        expected_attempts.insert(1, (1.0, False))
    assert attempts == expected_attempts
    if decision == "cutback":
        veto = step.attempted_increments[1]
        assert veto.checks["accepted"] is False and str(error) in veto.message
    assert step.accepted_load_factor == step.state_transaction.accepted_factor == 1.0
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=0, atol=2.e-9)
    np.testing.assert_allclose(
        state.committed_state_vectors(), reference.response.state.committed_state_vectors(),
        rtol=0, atol=2.e-8,
    )
    np.testing.assert_allclose(
        step.response.first_piola_stress.owned_values, reference.response.first_piola_stress.owned_values,
        rtol=0, atol=2.e-5,
    )
