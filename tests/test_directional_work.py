# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The same fixed-direction search on native serial and distributed systems."""

from dataclasses import replace

import dolfinx
from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import pytest
import ufl

from agentfem import dynamics, solvers
from agentfem.backends import _newton


def test_unsupported_search_is_never_silently_dropped():
    work = solvers.newton(line_search="directional_work")
    assert work.summary()["line_search"] == "directional_work"
    for adapter in (work.for_snes, work.for_affine_reduction):
        with pytest.raises(NotImplementedError, match="AFM-SOLVER-SEARCH.*directional_work"):
            adapter()
    stop = dynamics.UnilateralStop(normal=1., stiffness=8.)
    with pytest.raises(NotImplementedError, match="directional_work"):
        dynamics.generalized_response(mass=1., force=1., dt=.1, steps=1, method="newmark",
                                      stops=[stop], solver_options=work)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="live material step assembly")
@pytest.mark.parametrize("when", ["resume", "increment_started", "iteration"])
def test_replacing_search_cannot_advance_a_residual_only_history(when):
    from test_creep_prescribed_trial import make_step

    step = make_step("power")
    step.solve(until=.25)
    saved = step.solution.x.array.copy()
    state = step.state.snapshot()
    supported = step.solver_options
    work = replace(supported, line_search="directional_work")

    def change(event):
        if event.kind == when:
            step.solver_options = work

    if when == "resume":
        step.solver_options = work
    else:
        step.progress = change
    with pytest.raises(NotImplementedError, match="AFM-SOLVER-SEARCH.*directional_work"):
        step.solve(until=.5)
    assert step.accepted_time == .25 and len(step.accepted_increments) == 1
    np.testing.assert_array_equal(step.solution.x.array, saved)
    for key, value in step.state.snapshot().items():
        np.testing.assert_array_equal(value, state[key])
    step.solver_options, step.progress = supported, False
    step.solve(until=.5)
    assert step.accepted_time == .5


@pytest.mark.skipif(not dolfinx.has_petsc, reason="live material step assembly")
def test_material_policy_error_is_not_a_numerical_cutback():
    from test_small_strain_material_step import _problem

    model, u, _ = _problem()

    def change(event):
        if event.kind == "iteration":
            step.solver_options = solvers.newton(line_search="directional_work")

    step = model.step(target=u, progress=change)
    before = step.state.committed_state_vectors().copy()
    with pytest.raises(NotImplementedError, match="AFM-SOLVER-SEARCH"):
        step.solve()
    assert not step.attempted_increments and step.accepted_load_factor == 0.
    np.testing.assert_array_equal(step.solution.x.array, 0.)
    np.testing.assert_array_equal(step.state.committed_state_vectors(), before)


def _system(comm):
    domain = mesh.create_unit_interval(comm, 4)
    V = fem.functionspace(domain, ("DG", 0, (2,)))
    u = fem.Function(V)
    a, b = ufl.split(u)
    v, w = ufl.TestFunctions(V)
    residual = ((a-1.)*v + (b-4*a*a)*w) * ufl.dx
    return u, fem.form(residual), fem.form(ufl.derivative(residual, u))


@pytest.mark.skipif(not dolfinx.has_petsc, reason="uses compiled test forms")
@pytest.mark.parametrize("backend", ["petsc", "numpy"])
def test_native_search_uses_full_residual_and_restores_rejected_trial(backend, monkeypatch):
    comm = MPI.COMM_WORLD if backend == "petsc" else MPI.COMM_SELF
    u, r, j = _system(comm)
    if backend == "numpy":
        # Lend the same compiled integrals to the one-rank sparse assembler.
        monkeypatch.setattr(dolfinx, "has_petsc", False)
        r, j = ((r, None),), ((j, None),)
    linear = solvers.direct_solver(package="mumps" if comm.size > 1 else None)
    standard = solvers.NewtonSolverOptions(minimum_step_length=1., linear_solver=linear)
    rejected = _newton.attempt(u, r, j, (), standard)
    assert not rejected.converged and "could not reduce residual" in rejected.rejection_reason
    np.testing.assert_array_equal(u.x.array, 0.)

    history = []
    work = solvers.newton(line_search="directional_work", linear_solver=linear)
    solved = _newton.attempt(u, r, j, (), work, report=lambda i, norm, step: history.append(norm))
    assert solved.converged and solved.iterations == 2
    assert history[1] == pytest.approx(4 * history[0])
    np.testing.assert_allclose(u.x.array[::2], 1.)
    np.testing.assert_allclose(u.x.array[1::2], 4.)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="PETSc residual lifetime")
def test_work_interruption_releases_both_residuals_and_restores_field(monkeypatch):
    u, r, j = _system(MPI.COMM_SELF)
    captured = []
    original = _newton._work

    def interrupt(rhs, direction):
        captured.append(rhs)
        if len(captured) == 2:
            raise KeyboardInterrupt("trial work")
        return original(rhs, direction)

    monkeypatch.setattr(_newton, "_work", interrupt)
    with pytest.raises(KeyboardInterrupt, match="trial work"):
        _newton.attempt(u, r, j, (), solvers.newton(line_search="directional_work"))
    assert all(vec.handle == 0 for vec in captured)
    np.testing.assert_array_equal(u.x.array, 0.)


@pytest.mark.skipif(not dolfinx.has_petsc, reason="PETSc owned/ghost entries")
def test_work_sums_signed_owned_contributions_before_taking_absolute_value():
    from petsc4py import PETSc
    comm = MPI.COMM_WORLD
    ghost = (comm.rank + 1) % comm.size
    rhs = PETSc.Vec().createGhost([ghost], size=(1, comm.size), comm=comm)
    try:
        with rhs.localForm() as local:
            local.array[:] = [-3. if comm.rank == 0 else 2., 1.e8]
        assert _newton._work(rhs, np.ones(1)) == abs(-3. + 2. * (comm.size-1))
    finally:
        rhs.destroy()
