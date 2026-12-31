# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One constrained Newton correction path for live residual and tangent forms."""
from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import dataclass
import numpy as np
import dolfinx
import ufl

from ._cudss import CudaFactor, uses_cuda
from ._serial_factor import residual_norm
from ..kernel._incremental_runtime import (
    NewtonCorrection, NewtonEvaluation, run_newton_attempt,
)


def _check_options(options):
    from ._compiled_forms import UnsupportedForm
    from ._serial_factor import algebra, direct_options
    from ..solvers import NewtonSolverOptions

    if (not isinstance(options, NewtonSolverOptions)
            or options.linear_solver not in direct_options()):
        raise UnsupportedForm("Expected Newton with direct LU, MUMPS or nvidia_cudss.")
    return algebra(options.linear_solver.factor_solver_type)


def prepare(residual, tangent, solution, bcs, options):
    """Bind once. Coefficients, state and tangent values stay live."""
    if dolfinx.has_petsc:
        from ..assembly import make_form
        if uses_cuda(options.linear_solver):
            _check_options(options)
            if solution.function_space.mesh.comm.size != 1 or solution.x.array.dtype != np.float64:
                raise ValueError("nvidia_cudss requires one rank and real float64.")
        return make_form(residual), make_form(tangent)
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


def _serial_direction(tangent, free, rhs, options, plan=None):
    from ._serial_factor import close_factor
    from ._serial_linear import _factor, _matrix, SingularSystem

    direction = np.zeros_like(rhs)
    if not free.any():
        return direction, None
    matrix = _matrix(tangent, keep_blocks=plan is not None)
    factor = None
    try:
        if plan is not None:
            plan.refactor(matrix, free=free, reuse_numeric=True)
            return _refined_direction(plan, matrix, free, rhs, direction)
        factor = _factor(matrix, free, options.linear_solver.factor_solver_type)
        return _refined_direction(factor, matrix, free, rhs, direction)
    except SingularSystem as exc:
        return None, str(exc)
    finally:
        close_factor(factor)


def _refined_direction(factor, matrix, free, rhs, direction):
    load = rhs[free]
    scale = max(residual_norm(load), np.finfo(float).tiny)
    direction[free] = factor.solve(load)
    error = residual_norm((matrix @ direction - rhs)[free])
    if np.isfinite(error) and error > 1e-9 * scale:
        # Slender structures: keep the small correction separate until the
        # refined equation has passed the same residual gate. The actual
        # rounded displacement must still pass the nonlinear equilibrium test.
        defect = _accurate_defect(matrix.tocsr(), direction, rhs)[free]
        low = np.zeros_like(direction)
        low[free] = factor.solve(defect)
        error = residual_norm(defect - (matrix @ low)[free])
        direction += low
    if not np.isfinite(scale) or not np.isfinite(direction).all() or not error <= 1e-9 * scale:
        return None, "linear correction failed the free residual check"
    return direction, None


def equilibrium_info(options):
    return {"method": "newton",
            "algebra": "petsc_ksp" if dolfinx.has_petsc and not uses_cuda(options.linear_solver)
            else _check_options(options),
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
    return rhs, residual_norm(rhs)


def release(rhs):
    if not isinstance(rhs, np.ndarray):
        rhs.destroy()


def correction_plan(options, shared=None):
    """A procedure can lend its analysis to an attempt and close it on rejection."""
    if not uses_cuda(options.linear_solver):
        return nullcontext()
    return closing(CudaFactor()) if shared is None else nullcontext(shared)


def correction_direction(tangent, bcs, rhs, options, free, *, plan=None):
    if free is not None:
        if plan is not None and not uses_cuda(options.linear_solver):
            plan = None
        return _serial_direction(tangent, free, rhs, options, plan)
    if uses_cuda(options.linear_solver):
        # Preserve the compiled forms and PETSc reactions. Only the reduced
        # one-rank correction uses the same algebra as the installed-form path.
        from ._serial_linear import _set_constraints
        b = rhs.array_r
        fixed = _set_constraints(bcs, np.zeros_like(b))
        direction, reason = _serial_direction(((tangent, None),), ~fixed, b, options, plan)
        if direction is not None:
            # The lifted PETSc RHS already includes the effect on free rows.
            # Its identity rows still prescribe g - u for an unprojected trial.
            direction[fixed] = b[fixed]
        return direction, reason
    return _petsc_direction(tangent, bcs, rhs, options)


def _work(rhs, direction):
    """Absolute global work; PETSc array_r and the correction contain owned rows only."""
    serial = isinstance(rhs, np.ndarray)
    with np.errstate(invalid="ignore", over="ignore"):
        value = np.vdot(direction, rhs if serial else rhs.array_r)
    if not serial and rhs.comm.size > 1:
        from mpi4py import MPI
        # Sum signed contributions before taking the magnitude. Use a numeric
        # buffer, not an object collective, on the vector's own communicator.
        value = np.asarray(value)
        rhs.comm.tompi4py().Allreduce(MPI.IN_PLACE, value, op=MPI.SUM)
    return float(abs(value))


class _LineSearch:
    """One fixed direction for every trial. Never used as a convergence test."""

    def __init__(self, policy, direction, rhs, norm):
        self.direction = None
        self.initial = norm
        if policy.line_search == "directional_work":
            work = _work(rhs, direction)
            if work != 0.:  # A zero slope cannot decrease: use the residual norm.
                self.direction = direction
                self.initial = work

    @staticmethod
    def lengths(policy):
        """Include the configured lower bound, even for e.g. 0.7**2 vs 0.49."""
        minimum = policy.minimum_step_length
        alpha = 1.
        while alpha >= minimum:
            yield alpha
            reduced = alpha * policy.line_search_reduction
            if reduced >= alpha or alpha == minimum:
                return  # Multiplication rounded back to the current step.
            if reduced < minimum and reduced >= np.nextafter(minimum, 0.):
                reduced = minimum
            alpha = reduced

    def decreases(self, rhs, norm):
        if not np.isfinite(norm):
            return False
        merit = norm if self.direction is None else _work(rhs, self.direction)
        return np.isfinite(merit) and merit < self.initial


def attempt(solution, residual, tangent, bcs, options, *, update=None, report=None,
            translation=None, convergence_limit=None, shared_plan=None):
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
        if not np.isfinite(current.residual_norm):
            return NewtonCorrection(False, step_length=0., rejection_reason="non-finite residual")
        direction, reason = correction_direction(tangent, bcs, current.residual, options, free, plan=plan)
        if reason:
            return NewtonCorrection(False, step_length=0., rejection_reason=reason)

        search = _LineSearch(options, direction, current.residual, current.residual_norm)
        if not np.isfinite(search.initial):
            return NewtonCorrection(False, step_length=0., rejection_reason="non-finite directional work")
        base = x.copy()
        if translation is not None:
            from ..kernel._local_gradient import compensated_add
            tail = translation.tail.x.array
            base_tail = tail.copy()
        owned = slice(len(direction))
        accepted = False
        try:
            for alpha in search.lengths(options):
                if translation is not None:
                    x[owned], tail[owned] = compensated_add(
                        base[owned], base_tail[owned] + alpha * direction)
                    translation.tail.x.scatter_forward()
                else:
                    x[owned] = base[owned] + alpha * direction
                solution.x.scatter_forward()
                if options.line_search in {None, "basic"}:
                    accepted = True
                    return NewtonCorrection(True)
                trial = evaluate()
                try:
                    if search.decreases(trial.residual, trial.residual_norm):
                        accepted = True
                        return NewtonCorrection(True, step_length=alpha, next_evaluation=trial)
                finally:
                    if not accepted:
                        release(trial.residual)
            label = "directional work" if search.direction is not None else "residual"
            return NewtonCorrection(False, step_length=0.,
                                    rejection_reason=f"line search could not reduce {label}")
        finally:
            if not accepted:
                x[:] = base
                solution.x.scatter_forward()
                if translation is not None:
                    tail[:] = base_tail
                    translation.update()

    with correction_plan(options, shared_plan) as plan:
        return run_newton_attempt(options, evaluate=evaluate, correct=correct,
                                  release=release, on_iteration=report, convergence_limit=convergence_limit)


@dataclass(frozen=True)
class SerialNewtonInfo:
    converged: bool
    iterations: int
    function_norm: float
    rejection_reason: str | None
    linear_solver: str
    forms: str

    def as_dict(self):
        return {"kind": "serial_newton", **vars(self)}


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
    from ..solvers import direct_solver, newton

    defaults = {"pc_factor_mat_solver_type": "mumps", "snes_type": "newtonls",
                "ksp_type": "preonly", "pc_type": "lu",
                "snes_stol": 0.}
    for key, value in options.items():
        if key in {"snes_atol", "snes_rtol", "snes_max_it", "snes_error_if_not_converged"}:
            continue
        if key == "snes_linesearch_type" and value in {"basic", "bt"}:
            continue
        if key not in defaults or defaults[key] != value:
            raise UnsupportedForm(f"Requested {key}={value} requires PETSc. Use the full runtime.")
    policy = newton(linear_solver=direct_solver(package=options.get("pc_factor_mat_solver_type")),
                  absolute_tolerance=options.get("snes_atol", 1.e-10),
                  # Tool bracketing requests absolute-only convergence. Its
                  # zero relative limit is applied by the convergence callback.
                  relative_tolerance=(1.e-8 if options.get("snes_rtol") == 0.
                                      else options.get("snes_rtol", 1.e-8)),
                  maximum_iterations=options.get("snes_max_it", 50),
                  line_search=options.get("snes_linesearch_type", "bt"))
    _check_options(policy)
    return policy


def solve_serial(residual, solution, bcs, tangent, options, *, shared_plan=None):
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
    outcome = attempt(solution, r, j, constraints, selected, translation=translation,
                      shared_plan=shared_plan)
    if not outcome.converged and selected.error_if_not_converged:
        raise RuntimeError(f"AFM-NEWTON-FAILED: {outcome.rejection_reason}")
    info = equilibrium_info(selected)
    return solution, SerialNewtonInfo(outcome.converged, outcome.iterations, outcome.residual_norm,
                                      outcome.rejection_reason, info["algebra"], info["forms"])
