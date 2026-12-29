# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional staged CG/GMRES solves; no predictor dependency or automatic fallback."""

from dataclasses import replace
import math

import numpy as np
from dolfinx import fem
from dolfinx.fem.petsc import set_bc
from petsc4py import PETSc

from ._mpi_collectives import object_allgather
from .provenance import collective_call


def validate(problem, guess, source, retry):
    """Reject incompatible settings on all ranks before entering PETSc."""
    space = problem.solution.function_space
    comm = space.mesh.comm
    opts = problem.options

    def check():
        if opts.ksp_type not in {"cg", "gmres"}:
            raise ValueError("Checked solve requires cg or gmres.")
        if opts.rtol is None or opts.atol is None or opts.max_it is None:
            raise ValueError("Specify rtol, atol and max_it for a checked solve.")
        if not isinstance(retry, bool):
            raise ValueError("retry_from_zero must be a boolean.")
        if guess is None:
            if source is not None or retry:
                raise ValueError("source and retry_from_zero require an initial guess.")
            return
        if not isinstance(source, str) or not source or source.strip() != source:
            raise ValueError("Provide a nonempty initial guess source.")
        if not isinstance(guess, fem.Function) or guess.function_space is not space:
            raise ValueError(
                "Transfer the guess to the solution's exact function space first."
            )
        if (
            guess.x.array.dtype != problem.solution.x.array.dtype
            or not np.isfinite(guess.x.array).all()
        ):
            raise ValueError("Require finite initial values and matching scalar type.")

    collective_call(check, comm=comm, label="AFM-LINEAR-INITIAL")
    if comm.size > 1:
        data = (source, retry, problem.bc_assembly, opts.summary())
        if any(item != data for item in object_allgather(comm, data)):
            raise RuntimeError(
                "AFM-LINEAR-INITIAL: solve settings differ between ranks."
            )


def _number(x):
    return x if math.isfinite(x) else None


class CheckedSolve:
    """Own an independent KSP so the ordinary solve policy never changes."""

    def __init__(self, matrix, options, solution):
        from .solvers import create_ksp

        self.trial = fem.Function(solution.function_space, dtype=solution.x.array.dtype)
        self.ksp = create_ksp(matrix.comm, options)
        try:
            if options.ksp_type == "gmres":
                self.ksp.setPCSide(PETSc.PC.Side.RIGHT)
            self.ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            self.ksp.setOperators(matrix)
        except BaseException:
            self.destroy()
            raise

    def destroy(self):
        self.ksp.destroy()
        self.trial = None

    def run(self, problem, rhs, guess, retry):
        from .solvers import _linear_info

        record = problem._checked_record
        norm = float(rhs.norm())
        limit = max(float(problem.options.atol), float(problem.options.rtol) * norm)
        if not math.isfinite(norm) or not math.isfinite(limit):
            raise ValueError("AFM-LINEAR-NONFINITE: invalid RHS or tolerance.")
        record.update(rhs_norm=norm, threshold=limit, total_iterations=0)
        residual = rhs.duplicate()
        x = self.trial.x.petsc_vec

        def measure():
            problem.matrix.mult(x, residual)
            residual.axpy(-1.0, rhs)
            return float(residual.norm())

        try:
            for seed in (guess, None) if retry else (guess,):
                if seed is None:
                    x.set(0.0)
                else:
                    self.trial.x.array[:] = seed.x.array
                    x.stateIncrease()
                # Identical boundary values for cold, seeded and retry paths.
                set_bc(x, problem.bcs)
                initial = measure()
                if not math.isfinite(initial):
                    raise ValueError("AFM-LINEAR-NONFINITE: invalid initial residual.")
                # Cold starts may carry prescribed non-zero values. Do not
                # branch on rank-local BC counts for this collective setting.
                self.ksp.setInitialGuessNonzero(True)
                self.ksp.solve(rhs, x)
                info = _linear_info(self.ksp)
                set_bc(x, problem.bcs)
                actual = measure()
                accepted = bool(
                    info.converged
                    and math.isfinite(info.residual_norm)
                    and math.isfinite(actual)
                    and actual <= limit
                )
                record["total_iterations"] += info.iterations
                record["attempts"].append(
                    {
                        "initial_guess": "zero_free" if seed is None else "provided",
                        "initial_residual": initial,
                        "iterations": info.iterations,
                        "converged_reason": info.converged_reason,
                        "ksp_residual": _number(info.residual_norm),
                        "final_residual": _number(actual),
                        "accepted": accepted,
                    }
                )
                if accepted:
                    self.trial.x.scatter_forward()
                    problem.solution.x.array[:] = self.trial.x.array
                    problem.solution.x.petsc_vec.stateIncrease()
                    record["accepted"] = True
                    return replace(
                        info,
                        iterations=record["total_iterations"],
                        residual_norm=actual,
                    )
        finally:
            residual.destroy()
        raise RuntimeError(
            "AFM-LINEAR-CHECK: KSP or true residual gate failed; solution not replaced."
        )
