# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Nonlinear Newmark: rebind on structural changes, reassemble on every correction."""

import weakref

import numpy as np
import pytest
import ufl
from dolfinx import fem, has_petsc, mesh as dm
from mpi4py import MPI

from agentfem import constraints, fields, mesh, operators, solvers, time

pytestmark = pytest.mark.skipif(not has_petsc, reason="SNES lifecycle requires PETSc")


def _history(*, options=None, steps=4):
    line = dm.create_unit_interval(MPI.COMM_SELF, 1)
    q = fields.scalar_unknown(line, name="u")
    left = constraints.fixed(q, on=mesh.face(line, axis=0, value=0.0))
    right = mesh.face(line, axis=0, value=1.0)
    force = fem.Constant(line, 0.0)
    mass = fem.Constant(line, 1.0)
    balance = operators.from_ufl(
        (7 * q.value + q.value**3) * q.test * ufl.dx - force * q.test * right.measure,
        name="balance", role="residual",
    )
    step = time.nonlinear_newmark(
        q, mass=operators.mass_operator(q, density=mass), residual=balance,
        dt=0.25, steps=steps, constraints=[left], solver_options=options,
        initial_acceleration=lambda x: 0.0 * x[0],
    )
    step.problem.petsc_options_prefix = "newmark_trajectory_"
    return step, mass, force


def _motion(step):
    return np.array([x.value.x.array for x in (step.state.u, step.state.v, step.state.a)])


def test_bind_once_per_history_not_per_pause_or_newton_correction(monkeypatch):
    import dolfinx.fem.petsc as petsc

    original = petsc.NonlinearProblem
    created = []

    def build(*args, **kwargs):
        problem = original(*args, **kwargs)
        created.append(weakref.ref(problem))
        return problem

    monkeypatch.setattr(petsc, "NonlinearProblem", build)
    retained = _history()
    independent = _history()
    reference = _history()
    # The ordinary one-shot variational solver, with identical loads and tolerances.
    reference[0].problem._solve_workspace = None
    for i, (density, traction) in enumerate(((1., 5.), (2., -11.), (.5, 8.), (1., 0.)), 1):
        for history, scale in ((retained, 1.), (independent, -2.), (reference, 1.)):
            step, mass, force = history
            mass.value, force.value = density, scale * traction
            step.run(until_step=i)
            u, _, a = _motion(step)
            # For one linear element with u(0)=0, free shape N=x:
            # integral(N²)=1/3 and integral(N⁴)=1/5.
            fixed = int(step.problem.bcs[0].dof_indices()[0][0])
            assert u[fixed] == a[fixed] == 0.0
            j = 1 - fixed
            assert (density * a[j] + 7 * u[j]) / 3 + u[j]**3 / 5 == pytest.approx(
                scale * traction, abs=2.e-8, rel=2.e-8
            )
        np.testing.assert_allclose(_motion(retained[0]), _motion(reference[0]), rtol=1.e-13, atol=1.e-13)
        assert retained[0].problem.last_solve_info == reference[0].problem.last_solve_info
        assert len(created) == 2 + i
        if i < 4:
            assert created[0]() is not None and created[0]() is not created[1]()
    assert all(ref() is None for ref in created)
    report = retained[0].operator_lifecycle_summary()
    assert not report["matrix_reused"]
    assert (report["snes_setups"], report["snes_binding_reuses"]) == (1, 3)


@pytest.mark.parametrize("field,bad", [("dt", .125), ("parameters", time.newmark(beta=.3)),
                                           ("parameters", time.newmark(gamma=.6))])
def test_cannot_resume_using_a_predictor_for_a_different_corrector(field, bad):
    step, _, force = _history()
    force.value = 2.
    step.run(until_step=1)
    original, saved = getattr(step, field), _motion(step)
    setattr(step, field, bad)
    with pytest.raises(RuntimeError, match="dt and.*parameters"):
        step.run(until_step=2)
    assert step.completed_steps == 1 and step.accepted_times == [.25]
    np.testing.assert_array_equal(_motion(step), saved)
    setattr(step, field, original)
    step.run(until_step=2)
    assert step.accepted_times == [.25, .5]
    step.close()


def test_corrector_tracks_boundary_values_and_rebinds_on_replacement_or_policy_change():
    step, _, load = _history()
    load.value = 2.
    problem = step.problem
    step.run(until_step=1)
    # Probe the acceleration corrector directly, without committing a moving
    # support to the fixed-support time integrator.
    dof = int(problem.bcs[0].dof_indices()[0][0])
    V = problem.solution.function_space
    prescribed = fem.Constant(V.mesh, 2.0)
    problem.bcs[0] = fem.dirichletbc(prescribed, np.array([dof], dtype=np.int32), V)
    assert problem.solve().x.array[dof] == pytest.approx(2.)
    prescribed.value = -3.
    assert problem.solve().x.array[dof] == pytest.approx(-3.)
    assert step.operator_lifecycle_summary()["snes_setups"] == 2
    problem.solver_options = solvers.newton(line_search=None, maximum_iterations=13)
    problem.solve()
    assert step.operator_lifecycle_summary()["snes_setups"] == 3
    problem.petsc_options_prefix = "newmark_alternate_"
    problem.solve()
    assert step.operator_lifecycle_summary()["snes_setups"] == 4
    step.close()
    step.close()
    problem.solve()
    assert step.operator_lifecycle_summary()["snes_setups"] == 5
    step.close()


def test_rejected_corrector_discards_workspace_and_retries_from_last_accepted_motion():
    limited = solvers.newton(maximum_iterations=1, error_if_not_converged=False)
    step, _, load = _history(options=limited)
    step.run(until_step=1)
    saved = _motion(step)
    load.value = 100.
    with pytest.raises(RuntimeError, match="did not converge"):
        step.run(until_step=2)
    assert step.completed_steps == 1 and step.accepted_times == [step.dt]
    assert not step.problem.last_solve_info.converged
    assert step.problem._solve_workspace._problem is None
    np.testing.assert_array_equal(_motion(step), saved)
    np.testing.assert_array_equal(step.state.a_next.value.x.array, saved[2])
    step.problem.solver_options = solvers.newton()
    step.run()
    reference, _, other_load = _history()
    reference.run(until_step=1)
    other_load.value = 100.
    reference.run()
    np.testing.assert_array_equal(_motion(step), _motion(reference))


def test_external_snes_options_prevent_retaining_a_workspace():
    from petsc4py import PETSc

    step, _, _ = _history()
    step.problem.petsc_options_prefix = "newmark_external_"
    step.run(until_step=1)
    options = PETSc.Options(step.problem.petsc_options_prefix)
    options["snes_stol"] = 0.
    try:
        step.run()
    finally:
        del options["snes_stol"]
    report = step.operator_lifecycle_summary()
    assert (report["snes_setups"], report["snes_binding_reuses"]) == (4, 0)


def test_replacing_the_residual_invalidates_the_bound_automatic_tangent():
    step, _, load = _history()
    step.run(until_step=1)
    p = step.problem
    load.value = 2.
    p.residual_form = p.residual_form + p.solution * ufl.TestFunction(
        p.solution.function_space
    ) * ufl.dx
    step.run(until_step=2)
    u, _, a = _motion(step).sum(axis=1)
    assert (2 * a + 7 * u) / 3 + u**3 / 5 == pytest.approx(2.)
    assert step.operator_lifecycle_summary()["snes_setups"] == 2
    step.close()


@pytest.mark.parametrize("route", ["serial", "cuda"])
def test_switching_backend_preserves_dispatch_and_discards_snes(route, monkeypatch):
    import dolfinx
    from agentfem.backends import _newton

    step, _, _ = _history()
    step.run(until_step=1)
    saved = _motion(step)
    if route == "serial":
        monkeypatch.setattr(dolfinx, "has_petsc", False)
    else:
        step.problem.solver_options = solvers.newton(
            linear_solver=solvers.direct_solver(package="nvidia_cudss")
        )

    def reject(residual, solution, bcs, jacobian, options, *, shared_plan):
        assert options is step.problem.solver_options and shared_plan is None
        solution.x.array[:] = 123.
        raise RuntimeError("backend rejected correction")

    monkeypatch.setattr(_newton, "solve_serial", reject)
    with pytest.raises(RuntimeError, match="backend rejected"):
        step.run()
    assert step.problem._solve_workspace._problem is None
    np.testing.assert_array_equal(_motion(step), saved)
    np.testing.assert_array_equal(step.state.a_next.value.x.array, saved[2])


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires a distributed mesh")
def test_newmark_still_rejects_distributed_correctors():
    line = dm.create_unit_interval(MPI.COMM_WORLD, 4)
    q = fields.scalar_unknown(line, name="u")
    residual = operators.from_ufl(q.value**3 * q.test * ufl.dx, name="cubic", role="residual")
    with pytest.raises(ValueError, match="serial mesh"):
        time.nonlinear_newmark(q, mass=operators.mass_operator(q), residual=residual, dt=.1, steps=2)
