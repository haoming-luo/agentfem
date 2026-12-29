# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Run in serial and on two ranks with the same Python / MPI installation."""

import json

import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from petsc4py import PETSc

from agentfem import results, solvers

COMM = MPI.COMM_WORLD


def rod(method="cg", *, assembly="lifting", max_it=200, n=7):
    domain = mesh.create_unit_square(COMM, n, n)
    V = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    fixed = fem.Constant(domain, PETSc.ScalarType(2.0))
    source = fem.Constant(domain, PETSc.ScalarType(1.0))
    left = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0.0))
    bc = fem.dirichletbc(fixed, left, V)
    return (
        solvers.prepare_linear_problem(
            ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx,
            ufl.inner(source, v) * ufl.dx,
            fem.Function(V),
            bcs=[bc],
            bc_assembly=assembly,
            options=solvers.LinearSolverOptions(
                ksp_type=method, pc_type="jacobi", rtol=1e-10, atol=1e-12, max_it=max_it
            ),
        ),
        fixed,
        source,
        left,
    )


@pytest.mark.parametrize("method", ["cg", "gmres"])
@pytest.mark.parametrize("assembly", ["lifting", "matrix_elimination"])
def test_current_dirichlet_overrides_seed_without_changing_live_fields(
    method, assembly
):
    prepared, fixed, source, left = rod(method, assembly=assembly)
    with prepared as p:
        solution = p.solve_checked()
        cold = p.summary()["checked_solve"]
        assert cold["accepted"] and len(cold["attempts"]) == 1
        work = results.audit_linear_solve(cold, solver=p.options.summary(), source=None)
        assert work["iterations"] == cold["total_iterations"]
        assert cold["attempts"][0]["iterations"] > 0
        reference = solution.x.array.copy()
        seed = fem.Function(solution.function_space)
        seed.x.array[:] = reference
        seed.x.array[left] = -300.0
        before = seed.x.array.copy()
        assert p.solve_checked(initial_guess=seed, source="previous@1") is solution
        info = p.summary()["checked_solve"]
        assert info["accepted"] and info["source"] == "previous@1"
        assert (
            results.audit_linear_solve(
                info, solver=p.options.summary(), source="previous@1"
            )["iterations"]
            == 0
        )
        assert info["attempts"][0]["iterations"] == 0
        assert info["attempts"][0]["final_residual"] <= info["threshold"]
        np.testing.assert_array_equal(seed.x.array, before)
        np.testing.assert_allclose(solution.x.array, reference, rtol=1e-10)
        fixed.value = 4.0
        source.value = 0.0
        p.solve_checked(initial_guess=solution, source="previous@2")
        np.testing.assert_allclose(solution.x.array, 4.0, atol=1e-8)
        np.testing.assert_array_equal(solution.x.array[left], 4.0)
        assert not p.ksp.getInitialGuessNonzero()
        assert p.matrix_assembly_count == 1 and p.rhs_assembly_count == 3
        info = p.summary()
        json.dumps(info, allow_nan=False)
    assert info == p.summary()
    with pytest.raises(RuntimeError, match="closed"):
        prepared.solve_checked()


def test_zero_rhs_and_one_explicit_retry_are_accounted_for():
    prepared, fixed, source, _ = rod(max_it=1)
    with prepared as p:
        seed = fem.Function(p.solution.function_space)
        seed.x.array[:] = 1.0
        fixed.value = source.value = 0.0
        p.solution.x.array[:] = -2
        with pytest.raises(RuntimeError, match="AFM-LINEAR-CHECK"):
            p.solve_checked(initial_guess=seed, source="unhelpful")
        np.testing.assert_array_equal(p.solution.x.array, -2.0)
        assert p.last_solve_info is None
        assert not p.summary()["checked_solve"]["accepted"]
        assert len(p.summary()["checked_solve"]["attempts"]) == 1
        p.solve_checked(initial_guess=seed, source="unhelpful", retry_from_zero=True)
        np.testing.assert_array_equal(p.solution.x.array, 0.0)
        report = p.summary()["checked_solve"]
        assert report["accepted"] and report["threshold"] == 1e-12
        assert (
            results.audit_linear_solve(
                report,
                solver=p.options.summary(),
                source="unhelpful",
                retry_from_zero=True,
            )["retries"]
            == 1
        )
        assert [a["initial_guess"] for a in report["attempts"]] == [
            "provided",
            "zero_free",
        ]
        assert report["attempts"][0]["accepted"] is False
        assert report["total_iterations"] == p.last_solve_info.iterations == 1
        assert p.rhs_assembly_count == 2


def test_bad_seed_is_collective_and_never_silently_replaced():
    p, _, _, _ = rod()
    with p:
        p.solve_checked()
        saved = p.solution.x.array.copy()
        seed = fem.Function(p.solution.function_space)
        if COMM.rank == 0:
            seed.x.array[0] = np.nan
        with pytest.raises((RuntimeError, ValueError), match="finite"):
            p.solve_checked(initial_guess=seed, source="bad", retry_from_zero=True)
        np.testing.assert_array_equal(p.solution.x.array, saved)
        assert p.last_solve_info is None and "checked_solve" not in p.summary()
        assert p.rhs_assembly_count == 1
        other = fem.Function(
            fem.functionspace(p.solution.function_space.mesh, ("Lagrange", 1))
        )
        with pytest.raises((RuntimeError, ValueError), match="space"):
            p.solve_checked(initial_guess=other, source="wrong")
        with pytest.raises((RuntimeError, ValueError), match="source"):
            p.solve_checked(initial_guess=seed)
        if COMM.size > 1:
            seed.x.array[:] = 0.0
            with pytest.raises(RuntimeError, match="differ"):
                p.solve_checked(initial_guess=seed, source=str(COMM.rank))
        p.solve()
        assert "checked_solve" not in p.summary()


def test_preonly_rejected_at_preflight():
    p, _, _, _ = rod(method="preonly")
    with p:
        with pytest.raises((RuntimeError, ValueError), match="cg or gmres"):
            p.solve_checked()
        assert p.rhs_assembly_count == 0


def test_real_residual_gate_not_recursive_ksp_reason(monkeypatch):
    p, _, _, _ = rod()
    with p:
        p.solution.x.array[:] = 100.0
        p.solve_checked()
        saved = p.solution.x.array.copy()
        checked = p._checked
        original = checked.ksp

        class Damaged:
            def solve(self, rhs, trial):
                original.solve(rhs, trial)
                trial.shift(0.01)

            def __getattr__(self, key):
                return getattr(original, key)

        with monkeypatch.context() as patch:
            patch.setattr(checked, "ksp", Damaged())
            with pytest.raises(RuntimeError, match="AFM-LINEAR-CHECK"):
                p.solve_checked()
        record = p.summary()["checked_solve"]
        assert not record["accepted"]
        assert record["attempts"][0]["converged_reason"] > 0
        assert record["attempts"][0]["final_residual"] > record["threshold"]
        assert p.last_solve_info is None
        np.testing.assert_array_equal(saved, p.solution.x.array)


@pytest.mark.parametrize("kind", ["steady-heat", "elasticity"])
def test_model_step_same_physical_workflow_and_result(kind):
    from agentfem import studies, models, fields, constitutive, mesh as amesh
    from agentfem.constitutive import elasticity

    domain = amesh.rectangle((0.0, 0.0), (1.0, 1.0), (5, 4), comm=COMM)
    left = amesh.boundary(domain, lambda x: np.isclose(x[0], 0), name="left", tag=1)
    if kind == "steady-heat":
        study = studies.steady_heat_transfer(dimension=2)
        m = models.create(study=study, mesh=domain)
        target = m.field(fields.temperature(domain))
        m.material(
            constitutive.thermoelastic(
                name="solid",
                young=1e6,
                poisson=0.3,
                density=1.0,
                thermal_expansion=1e-5,
                conductivity=10.0,
                specific_heat=500.0,
                reference_temperature=300.0,
            )
        )
        m.prescribed_temperature(target, 2.0, on=left)
        m.heat_source(1.0)
    else:
        study = studies.static_solid(dimension=2, assumption="plane_strain")
        m = models.create(study=study, mesh=domain)
        target = m.field(fields.displacement(domain))
        m.material(elasticity.isotropic_elastic(young=1e6, poisson=0.3, density=1.0))
        m.clamp(target, on=left)
        m.gravity((0.0, -1.0))
    opts = solvers.LinearSolverOptions(
        ksp_type="cg", pc_type="jacobi", rtol=1e-10, atol=1e-12, max_it=1000
    )
    step = m.step(target=target, solver_options=opts)
    baseline = step.solve_result(start=solvers.LinearStart())
    saved = target.value.x.array.copy()
    initial = fields.empty_like(target)
    fields.unwrap(initial).x.array[:] = saved
    live = step.solve_result(start=solvers.LinearStart(initial, source="previous"))
    np.testing.assert_allclose(saved, target.value.x.array, rtol=1e-9, atol=1e-12)
    assert set(baseline.fields) == set(live.fields)
    info = live.metadata["step"]["problem"]["linear_lifecycle"]["checked_solve"]
    assert info["accepted"] and info["total_iterations"] == 0
    assert info["source"] == "previous"
    fields.unwrap(initial).x.array[:] = np.nan
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        step.solve_result(start=solvers.LinearStart(initial, source="bad"))
    assert step.problem.last_solve_info is None
    assert step.problem.last_lifecycle_summary is None
    assert (
        "checked_solve"
        not in step.solve_result().metadata["step"]["problem"]["linear_lifecycle"]
    )
    assert live.metadata["step"]["problem"]["linear_lifecycle"]["checked_solve"] == info
    assert info["criterion"] == "unpreconditioned_l2_rhs" and info["pc_side"] == "left"
    fields.unwrap(initial).x.array[:] = saved
    start = solvers.LinearStart(initial, source="previous", retry_from_zero=True)
    with step.problem.prepare() as p:
        assert step.solve(prepared=p, start=start) is target.value
        assert step.problem.last_lifecycle_summary["checked_solve"]["retry_from_zero"]
        assert p.last_solve_info.iterations == 0
        step.problem.solve_prepared(p)
        assert "checked_solve" not in step.problem.last_lifecycle_summary
        with pytest.raises(TypeError, match="LinearStart"):
            step.problem.solve_prepared(p, start=True)
        assert step.problem.last_solve_info is None
    result = step.problem.solve_result(start=start)
    checked = result.metadata["problem"]["linear_lifecycle"]["checked_solve"]
    assert checked["accepted"] and checked["source"] == "previous"
    with rod()[0] as other:
        with pytest.raises(ValueError, match="this solution"):
            step.problem.solve_prepared(other, start=start)
    assert step.problem.last_lifecycle_summary is None
    step.problem.mpc_constraint = object()
    with pytest.raises(NotImplementedError, match="MPC"):
        step.problem.solve(start=start)


def test_checked_operator_refresh_and_cleanup():
    domain = mesh.create_unit_square(COMM, 5, 5)
    V = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    weight = fem.Constant(domain, PETSc.ScalarType(1.0))
    source = fem.Constant(domain, PETSc.ScalarType(6.0))
    with solvers.prepare_linear_problem(
        weight * ufl.inner(u, v) * ufl.dx,
        ufl.inner(source, v) * ufl.dx,
        fem.Function(V),
        options=solvers.LinearSolverOptions(
            ksp_type="cg", pc_type="jacobi", rtol=1e-10, atol=1e-12, max_it=100
        ),
    ) as p:
        p.solve_checked()
        old = p.summary()
        np.testing.assert_allclose(p.solution.x.array, 6.0, atol=1e-8)
        weight.value = 3.0
        p.refresh_matrix()
        assert "checked_solve" not in p.summary()
        p.solve_checked(initial_guess=p.solution, source="old")
        np.testing.assert_allclose(p.solution.x.array, 2.0, atol=1e-8)
        ksp = p._checked.ksp
        assert old["checked_solve"]["source"] is None
    assert not ksp and p.closed


def test_unchecked_limits_and_incomplete_seed_policy_are_not_silent():
    from dataclasses import replace

    p, _, _, _ = rod()
    with p:
        for invalid in [{"retry_from_zero": True}, {"source": "absent"}]:
            with pytest.raises((RuntimeError, ValueError), match="require"):
                p.solve_checked(**invalid)
        p.options = replace(p.options, rtol=None)
        with pytest.raises((RuntimeError, ValueError), match="rtol"):
            p.solve_checked()
        assert not p.rhs_assembly_count


def test_staged_failure_cannot_publish_an_old_solution(monkeypatch):
    p, _, _, _ = rod()
    with p:
        p.solve_checked()
        saved = p.solution.x.array.copy()
        ksp = p._checked.ksp

        class Raise:
            def __getattr__(self, name):
                return getattr(ksp, name)

            def solve(self, rhs, x):
                x.set(-10.0)
                raise RuntimeError("Backend exception")

        with monkeypatch.context() as patch:
            patch.setattr(p._checked, "ksp", Raise())
            with pytest.raises(RuntimeError, match="Backend exception"):
                p.solve_checked(
                    initial_guess=p.solution, source="old", retry_from_zero=True
                )
        assert p.last_solve_info is None and p.solve_count == 1
        assert not p.summary()["checked_solve"]["accepted"]
        np.testing.assert_array_equal(saved, p.solution.x.array)
        p.solve_checked()
        assert p.summary()["checked_solve"]["accepted"]
        report = p.summary()
        report["checked_solve"]["attempts"][0]["iterations"] = -1
        assert p.summary()["checked_solve"]["attempts"][0]["iterations"] > 0
