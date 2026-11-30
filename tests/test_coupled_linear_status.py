# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: field stagnation cannot override a failed participant solve."""
from dataclasses import replace
from pathlib import Path
import runpy
import numpy as np
import pytest


def test_creep_heat_rejects_failed_linear_status(monkeypatch):
    from agentfem import solvers
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "tools/profile_thermal_creep.py"))["make_step"]
    step = make_step(1, 2)
    step.solver_options = replace(step.solver_options,
        linear_solver=replace(step.solver_options.linear_solver, error_if_not_converged=False))
    initial = step.temperature.value.x.array.copy()
    original = solvers.PreparedLinearProblem.solve

    def failed(problem):
        result = original(problem)
        problem.last_solve_info = replace(problem.last_solve_info, converged_reason=-11)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(solvers.PreparedLinearProblem, "solve", failed)
        with pytest.raises(RuntimeError, match="linear|KSP|converg"):
            step.solve()
    assert step.accepted_time == 0.
    np.testing.assert_array_equal(step.temperature.value.x.array, initial)
    step.solve()
    assert step.accepted_time == step.duration


@pytest.mark.parametrize("participant", ["thermal", "mechanical"])
@pytest.mark.parametrize("failure", ["status", RuntimeError, KeyboardInterrupt])
def test_thermoelastic_rejects_failed_participant_and_retries(monkeypatch, participant, failure):
    from agentfem import solvers
    from mpi4py import MPI
    make_step = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "tests/test_thermoelastic_procedure.py"))["make_step"]
    with make_step() as step:
        initial = (step.u.value.x.array.copy(), step.theta.value.x.array.copy())
        selected = getattr(step, participant)
        original = solvers.PreparedLinearProblem.solve

        def failed(problem):
            result = original(problem)
            if problem is selected and MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-1:
                if failure == "status":
                    problem.last_solve_info = replace(problem.last_solve_info, converged_reason=-11)
                else:
                    raise failure("injected participant interruption")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(solvers.PreparedLinearProblem, "solve", failed)
            with pytest.raises((RuntimeError, KeyboardInterrupt)):
                step.advance()
        assert step.completed_steps == 0 and step.history == []
        np.testing.assert_array_equal(step.u.value.x.array, initial[0])
        np.testing.assert_array_equal(step.theta.value.x.array, initial[1])
        step.run()
        assert step.completed_steps == 3
        with make_step() as reference:
            reference.run()
            np.testing.assert_allclose(step.u.value.x.array, reference.u.value.x.array,
                                       rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(step.theta.value.x.array, reference.theta.value.x.array,
                                       rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("raise_on_failure", [False, True])
def test_real_mumps_factor_failure_can_be_retried(raise_on_failure):
    import ufl
    from dolfinx import fem
    from mpi4py import MPI
    from petsc4py import PETSc
    from agentfem import fields, mesh, solvers
    from agentfem.time._staggered import solve_linear_participant

    if not PETSc.Sys.hasExternalPackage("mumps"):
        pytest.skip("MUMPS backend required for real factor failure")
    domain = mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=MPI.COMM_WORLD)
    field = fields.scalar_unknown(domain, degree=1, name="factor_recovery")
    with solvers.prepare_linear_problem(
        field.trial*field.test*ufl.dx,
        fem.Constant(domain, 1.)*field.test*ufl.dx,
        field.value,
        options=solvers.LinearSolverOptions(ksp_type="preonly", pc_type="lu",
            factor_solver_type="mumps", error_if_not_converged=raise_on_failure),
    ) as problem:
        problem.matrix.zeroEntries()
        with pytest.raises((RuntimeError, PETSc.Error)):
            solve_linear_participant(problem)
        assert not problem.closed
        problem.refresh_matrix()
        solve_linear_participant(problem)
        assert problem.last_solve_info.converged
        np.testing.assert_allclose(field.value.x.array, 1., rtol=1e-12, atol=1e-14)
