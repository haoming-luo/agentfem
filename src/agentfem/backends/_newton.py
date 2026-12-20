# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One constrained Newton correction path for live residual and tangent forms."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import dolfinx
from dolfinx import fem
import ufl

from ..kernel._incremental_runtime import (
    NewtonCorrection, NewtonEvaluation, run_newton_attempt,
)


def _check_options(options):
    from ._compiled_forms import UnsupportedForm
    from ..solvers import direct_solver, NewtonSolverOptions

    if not isinstance(options, NewtonSolverOptions) or options.linear_solver != direct_solver():
        raise UnsupportedForm("Expected Newton with the default direct linear solve.")


def prepare(residual, tangent, solution, bcs, options):
    """Bind once. Coefficients, state and tangent values stay live."""
    if dolfinx.has_petsc:
        return fem.form(residual), fem.form(tangent)
    from ._serial_linear import _terms, UnsupportedForm

    V = solution.function_space
    _check_options(options)
    if (V.mesh.comm.size != 1 or solution.x.array.dtype != np.float64
            or any(not V._cpp_object.contains(bc.function_space) for bc in bcs)):
        raise UnsupportedForm("Expected serial float64 data and constraints on the solution space.")
    if len(residual.arguments()) != 1 or len(tangent.arguments()) != 2:
        raise UnsupportedForm("Expected a residual and its bilinear tangent.")
    return _terms(residual, V), _terms(tangent, V)


def _petsc_direction(tangent_form, bcs, rhs, options):
    from dolfinx.fem import petsc
    from ..solvers import solve_matrix_system

    tangent = petsc.assemble_matrix(tangent_form, bcs=bcs)
    correction = None
    try:
        tangent.assemble()
        correction = rhs.duplicate()
        correction.set(0.)
        info = solve_matrix_system(tangent, rhs, correction, options.linear_solver,
                                   raise_on_failure=False)
        if not info.converged:
            return None, f"linear correction failed: KSP reason {info.converged_reason}"
        return correction.array_r.copy(), None
    finally:
        if correction is not None:
            correction.destroy()
        tangent.destroy()


def _serial_direction(tangent, free, rhs):
    from ._serial_linear import _factor, _matrix, SingularSystem

    matrix = _matrix(tangent)
    direction = np.zeros_like(rhs)
    if not free.any():
        return direction, None
    try:
        direction[free] = _factor(matrix, free).solve(rhs[free])
    except SingularSystem as exc:
        return None, str(exc)
    error = np.linalg.norm((matrix @ direction - rhs)[free])
    scale = max(np.linalg.norm(rhs[free]), np.finfo(float).tiny)
    if not np.isfinite(direction).all() or not error <= 1e-9 * scale:
        return None, "linear correction failed the free residual check"
    return direction, None


def equilibrium_info():
    return {"method": "newton",
            "algebra": "petsc_ksp" if dolfinx.has_petsc else "scipy.sparse.linalg.splu",
            "forms": "jit" if dolfinx.has_petsc else "precompiled"}


def constrain(solution, bcs, options):
    """Project onto this trial's prescribed values; serial corrections use free rows."""
    free = None
    if dolfinx.has_petsc:
        from dolfinx.fem import petsc
        petsc.set_bc(solution.x.petsc_vec, bcs)
    else:
        from ._serial_linear import _set_constraints
        _check_options(options)
        free = ~_set_constraints(bcs, solution.x.array)
    solution.x.scatter_forward()
    return free


def correction_rhs(residual, tangent, bcs, solution, free):
    if free is None:
        from ..assembly import _assemble_newton_rhs
        return _assemble_newton_rhs(residual, tangent, bcs, solution)
    from ._serial_linear import _assemble
    rhs = -_assemble(residual)
    rhs[~free] = 0.
    return rhs, float(np.linalg.norm(rhs))


def release(rhs):
    if not isinstance(rhs, np.ndarray):
        rhs.destroy()


def correction_direction(tangent, bcs, rhs, options, free):
    if free is not None:
        return _serial_direction(tangent, free, rhs)
    return _petsc_direction(tangent, bcs, rhs, options)


def attempt(solution, residual, tangent, bcs, options, *, update=None, report=None):
    """Solve on the current Dirichlet manifold; the owner accepts or restores state."""
    x = solution.x.array
    free = constrain(solution, bcs, options)

    def evaluate():
        payload = update() if update else None
        rhs, norm = correction_rhs(residual, tangent, bcs, solution, free)
        return NewtonEvaluation(payload, rhs, norm)

    def correct(current, iteration):
        direction, reason = correction_direction(tangent, bcs, current.residual, options, free)
        if reason:
            return NewtonCorrection(False, step_length=0., rejection_reason=reason)

        base = x.copy()
        alpha = 1.
        while alpha + 1.e-15 >= options.minimum_step_length:
            x[:] = base
            x[:len(direction)] += alpha * direction
            solution.x.scatter_forward()
            if options.line_search in {None, "basic"}:
                return NewtonCorrection(True)
            trial = evaluate()
            if np.isfinite(trial.residual_norm) and trial.residual_norm < current.residual_norm:
                return NewtonCorrection(True, step_length=alpha, next_evaluation=trial)
            release(trial.residual)
            alpha *= options.line_search_reduction
        return NewtonCorrection(False, step_length=0., rejection_reason="line search could not reduce residual")

    return run_newton_attempt(options, evaluate=evaluate, correct=correct,
                              release=release, on_iteration=report)


@dataclass(frozen=True)
class SerialNewtonInfo:
    converged: bool
    iterations: int
    function_norm: float
    rejection_reason: str | None

    def as_dict(self):
        return {"kind": "serial_newton", "linear_solver": "scipy.sparse.linalg.splu",
                "forms": "precompiled", **vars(self)}


def automatic_tangent(residual, solution):
    """Drop only integrals independent of the unknown, before UFL differentiation."""
    dependent = [i for i in residual.integrals()
                 if any(c is solution for c in ufl.algorithms.extract_coefficients(i.integrand()))]
    if not dependent:
        from ._compiled_forms import UnsupportedForm
        raise UnsupportedForm("The residual does not depend on the solution field.")
    return ufl.derivative(ufl.Form(dependent), solution)


def solve_serial(residual, solution, bcs, tangent, options):
    """One single-field attempt; the public solver owns rollback on both backends."""
    from ..solvers import newton

    selected = newton() if options is None else options
    constraints = tuple(bcs or ())
    if tangent is None:
        tangent = automatic_tangent(residual, solution)
    r, j = prepare(residual, tangent, solution, constraints, selected)
    outcome = attempt(solution, r, j, constraints, selected)
    if not outcome.converged and selected.error_if_not_converged:
        raise RuntimeError(f"AFM-NEWTON-FAILED: {outcome.rejection_reason}")
    return solution, SerialNewtonInfo(outcome.converged, outcome.iterations, outcome.residual_norm,
                                      outcome.rejection_reason)
