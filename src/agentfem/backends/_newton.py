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

    from ._serial_direct import check_package
    package = getattr(getattr(options, "linear_solver", None), "factor_solver_type", None)
    check_package(package)
    if not isinstance(options, NewtonSolverOptions) or options.linear_solver != direct_solver(package=package):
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


def _accurate_defect(matrix, x, rhs):
    """Compute b-Ax with compensated products and row sums, even on Win64.

    Used only when ordinary sparse matvecs fail the Newton correction check.
    Splitting binary64 into high/low words avoids relying on extended precision.
    """
    def split(values):
        scaled = (2.**27 + 1.) * values
        high = scaled - (scaled - values)
        return high, values - high

    a, v = matrix.data, x[matrix.indices]
    ah, al = split(a)
    vh, vl = split(v)
    products = a * v
    tails = ((ah * vh - products) + ah * vl + al * vh) + al * vl
    # Each row has its own accumulator. TwoSum recovers roundoff at each add.
    total = rhs.copy()
    lost = np.zeros_like(total)
    start = matrix.indptr[:-1]
    counts = np.diff(matrix.indptr)
    for j in range(counts.max(initial=0)):
        rows = np.flatnonzero(counts > j)
        k = start[rows] + j
        before = total[rows]
        after = before - products[k]
        part = after - before
        lost[rows] += (before - (after - part)) - (products[k] + part) - tails[k]
        total[rows] = after
    return total + lost


def _serial_direction(tangent, free, rhs, package=None):
    from ._serial_linear import _factor, _matrix, SingularSystem

    matrix = _matrix(tangent)
    direction = np.zeros_like(rhs)
    if not free.any():
        return direction, None
    try:
        factor = _factor(matrix, free, package)
        direction[free] = factor.solve(rhs[free])
    except SingularSystem as exc:
        return None, str(exc)
    error = np.linalg.norm((matrix @ direction - rhs)[free])
    scale = max(np.linalg.norm(rhs[free]), np.finfo(float).tiny)
    if np.isfinite(error) and error > 1e-9 * scale:
        # Slender structures: keep the small correction separate until the
        # refined equation has passed the same residual gate. The actual
        # rounded displacement must still pass the nonlinear equilibrium test.
        defect = _accurate_defect(matrix, direction, rhs)[free]
        low = np.zeros_like(direction)
        low[free] = factor.solve(defect)
        error = np.linalg.norm(defect - (matrix @ low)[free])
        direction += low
    if not np.isfinite(direction).all() or not error <= 1e-9 * scale:
        return None, "linear correction failed the free residual check"
    return direction, None


def equilibrium_info(options=None):
    from ._serial_direct import algebra
    package = getattr(getattr(options, "linear_solver", None), "factor_solver_type", None)
    return {"method": "newton",
            "algebra": "petsc_ksp" if dolfinx.has_petsc else algebra(package),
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
        return _serial_direction(tangent, free, rhs, options.linear_solver.factor_solver_type)
    return _petsc_direction(tangent, bcs, rhs, options)


def attempt(solution, residual, tangent, bcs, options, *, update=None, report=None,
            translation=None, convergence_limit=None):
    """Solve on the current Dirichlet manifold; the owner accepts or restores state."""
    x = solution.x.array
    free = constrain(solution, bcs, options)

    def evaluate():
        if translation is not None:
            translation.update()
        payload = update() if update else None
        rhs, norm = correction_rhs(residual, tangent, bcs, solution, free)
        return NewtonEvaluation(payload, rhs, norm)

    def correct(current, iteration):
        direction, reason = correction_direction(tangent, bcs, current.residual, options, free)
        if reason:
            return NewtonCorrection(False, step_length=0., rejection_reason=reason)

        base = x.copy()
        if translation is not None:
            from ..kernel._local_gradient import compensated_add
            tail = translation.tail.x.array
            base_tail = tail.copy()
        alpha = 1.
        while alpha + 1.e-15 >= options.minimum_step_length:
            x[:] = base
            if translation is not None:
                x[:], tail[:] = compensated_add(base, base_tail + alpha * direction)
            else:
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
                              release=release, on_iteration=report, convergence_limit=convergence_limit)


@dataclass(frozen=True)
class SerialNewtonInfo:
    converged: bool
    iterations: int
    function_norm: float
    rejection_reason: str | None
    linear_solver: str = "scipy.sparse.linalg.splu"

    def as_dict(self):
        return {"kind": "serial_newton",
                "forms": "precompiled", **vars(self)}


def automatic_tangent(residual, solution):
    """Drop only integrals independent of the unknown, before UFL differentiation."""
    dependent = [i for i in residual.integrals()
                 if any(c is solution for c in ufl.algorithms.extract_coefficients(i.integrand()))]
    if not dependent:
        from ._compiled_forms import UnsupportedForm
        raise UnsupportedForm("The residual does not depend on the solution field.")
    return ufl.derivative(ufl.Form(dependent), solution)


def _gradient_translation(residual, solution):
    """Local coordinates only for gradient-only vector Q2 residuals.

    A fresh scratch field per attempt prevents failed trial corrections from
    becoming part of accepted displacement or restart state.
    """
    V = solution.function_space
    if (solution.ufl_shape != (2,) or V.mesh.topology.cell_name() != "quadrilateral"
            or V.dofmap.bs != 2 or V.element.basix_element.degree != 2):
        return None
    from ufl.corealg.traversal import unique_pre_traversal
    from ..kernel._local_gradient import LocalTranslation
    for integral in residual.integrals():
        for node in unique_pre_traversal(integral.integrand()):
            if any(arg is solution for arg in node.ufl_operands) and not isinstance(
                    node, ufl.differentiation.Grad):
                return None
    return LocalTranslation(solution)


def direct_policy(options):
    """Translate the common direct Newton subset without dropping solver requests."""
    from ._compiled_forms import UnsupportedForm
    from ..solvers import newton, direct_solver
    from ._serial_direct import check_package

    defaults = {"snes_type": "newtonls", "ksp_type": "preonly", "pc_type": "lu",
                "snes_stol": 0.}
    package = options.get("pc_factor_mat_solver_type")
    if package == "mumps":
        check_package(package)
        defaults["pc_factor_mat_solver_type"] = package
    for key, value in options.items():
        if key in {"snes_atol", "snes_rtol", "snes_max_it", "snes_error_if_not_converged"}:
            continue
        if key == "snes_linesearch_type" and value in {"basic", "bt"}:
            continue
        if key not in defaults or defaults[key] != value:
            raise UnsupportedForm(f"Requested {key}={value} requires PETSc. Use the full runtime.")
    return newton(linear_solver=direct_solver(package=package),
                  absolute_tolerance=options.get("snes_atol", 1.e-10),
                  # Tool bracketing requests absolute-only convergence. Its
                  # zero relative limit is applied by the convergence callback.
                  relative_tolerance=(1.e-8 if options.get("snes_rtol") == 0.
                                      else options.get("snes_rtol", 1.e-8)),
                  maximum_iterations=options.get("snes_max_it", 50),
                  line_search=options.get("snes_linesearch_type", "bt"))


def solve_serial(residual, solution, bcs, tangent, options):
    """One single-field attempt; the public solver owns rollback on both backends."""
    from ..solvers import newton

    selected = newton() if options is None else options
    constraints = tuple(bcs or ())
    if tangent is None:
        tangent = automatic_tangent(residual, solution)
    translation = _gradient_translation(residual, solution)
    if translation is not None:
        residual = ufl.replace(residual, {solution: translation.field})
    r, j = prepare(residual, tangent, solution, constraints, selected)
    outcome = attempt(solution, r, j, constraints, selected, translation=translation)
    if not outcome.converged and selected.error_if_not_converged:
        raise RuntimeError(f"AFM-NEWTON-FAILED: {outcome.rejection_reason}")
    return solution, SerialNewtonInfo(outcome.converged, outcome.iterations, outcome.residual_norm,
                                      outcome.rejection_reason, equilibrium_info(selected)["algebra"])
