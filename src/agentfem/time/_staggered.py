# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private same-mesh fixed-point iteration used by coupled Procedures.

Owns iteration scratch and compiled residual norms, not accepted fields, time,
physics, checkpointing or a reference solution. The caller must enclose run()
in its State transaction and commit only after its acceptance checks pass.
"""

from math import isfinite

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from ..provenance import collective_call
from ..backends._compiled_forms import compile_integral


def solve_linear_participant(problem):
    """Require a converged subproblem before the outer iteration may continue."""
    result, error = None, None
    try:
        result = problem.solve()
    except BaseException as exc:
        error = exc

    def require_success():
        if error is not None:
            raise error
        info = problem.last_solve_info
        if info is None or not info.converged:
            reason = getattr(info, 'converged_reason', None)
            raise RuntimeError(f"Coupled linear solve did not converge: KSP reason {reason}.")

    try:
        # Check after all ranks return from the collective linear solve.
        collective_call(require_success, comm=problem.solution.function_space.mesh.comm,
                        label="accept coupled linear participant")
    except BaseException as original:
        # Clear failed factors while preserving the owner's forms and policy.
        try:
            if hasattr(problem, "ksp"):
                problem.ksp.reset()
                problem.ksp.setOperators(problem.matrix)
            else:
                problem.close()
        except Exception as cleanup:
            raise original from cleanup
        raise
    return result


class StaggeredFieldIteration:
    def __init__(self, fields):
        self.fields = dict(fields)
        if not self.fields:
            raise ValueError("At least one coupled field is required.")
        domain = next(iter(self.fields.values())).function_space.mesh
        if any(f.function_space.mesh is not domain for f in self.fields.values()):
            raise ValueError("Coupled iteration requires one shared mesh.")
        self.comm = domain.comm
        declaration = tuple(self.fields)
        if any(item != declaration for item in self.comm.allgather(declaration)):
            raise ValueError("AFM-COUPLING-003: field order differs across ranks.")
        dx = ufl.Measure("dx", domain=domain)
        space = next(iter(self.fields.values())).function_space
        self.volume = self._sum(compile_integral(fem.Constant(domain, 1.0) * dx, space))
        if self.volume <= 0:
            raise ValueError("Coupled iteration requires positive domain volume.")
        self.previous = {
            name: fem.Function(f.function_space) for name, f in self.fields.items()
        }
        # Compile once. The coefficients change, not their forms or measures.
        self.norm_forms = {}
        for name, field in self.fields.items():
            delta = field - self.previous[name]
            self.norm_forms[name] = (
                compile_integral(ufl.inner(delta, delta) * dx, field.function_space),
                compile_integral(ufl.inner(field, field) * dx, field.function_space),
            )

    def _sum(self, form):
        value = float(self.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM).real)
        if not isfinite(value):
            raise RuntimeError("AFM-COUPLING-002: non-finite coupled field norm.")
        return value

    def run(
        self,
        solves,
        *,
        absolute_tolerances,
        rtol,
        relaxation,
        max_iterations,
        decoupled=False,
        acceptance=None,
    ):
        """Return converged trial history; optional physics checks may require more iterations.

        The caller still owns accepted state. ``acceptance`` is evaluated only
        after field convergence and must return a Boolean on every rank.
        """
        solves = tuple(solves)
        tolerances = dict(absolute_tolerances)
        declaration = (
            tuple(tolerances.items()),
            rtol,
            relaxation,
            max_iterations,
            bool(decoupled),
            len(solves),
            "absent" if acceptance is None else "callable" if callable(acceptance) else "invalid",
        )
        if any(item != declaration for item in self.comm.allgather(declaration)):
            raise ValueError("AFM-COUPLING-003: iteration policy differs across ranks.")
        if (
            set(tolerances) != set(self.fields)
            or not solves
            or type(max_iterations) is not int
            or max_iterations < 1
            or not all(isfinite(v) and v > 0 for v in (*tolerances.values(), rtol))
            or not isfinite(relaxation)
            or not 0 < relaxation <= 1
            or (acceptance is not None and not callable(acceptance))
        ):
            raise ValueError(
                "Finite positive field tolerances, integer iteration limit and 0 < relaxation <= 1 required."
            )
        residuals = []
        for iteration in range(1, max_iterations + 1):
            for name, field in self.fields.items():
                self.previous[name].x.array[:] = field.x.array
                self.previous[name].x.scatter_forward()
            for solve in solves:
                solve()
            record = {"iteration": iteration}
            converged = True
            for name, (difference, magnitude) in self.norm_forms.items():
                absolute = float(np.sqrt(max(0.0, self._sum(difference) / self.volume)))
                scale = float(np.sqrt(max(0.0, self._sum(magnitude) / self.volume)))
                record[f"{name}_absolute"] = absolute
                record[f"{name}_relative"] = absolute / scale if scale else None
                converged = converged and absolute <= tolerances[name] + rtol * scale
            residuals.append(record)
            if decoupled or converged:
                if acceptance is None:
                    return residuals
                record["physical_accepted"] = self._acceptance(acceptance)
                if record["physical_accepted"]:
                    return residuals
            if iteration == max_iterations:
                raise RuntimeError(
                    "AFM-COUPLING-001: outer iteration exhausted; window rejected."
                )
            for name, field in self.fields.items():
                previous = self.previous[name].x.array
                field.x.array[:] = previous + relaxation * (field.x.array - previous)
                field.x.scatter_forward()
        raise AssertionError("Validated positive iteration limit must return or fail.")

    def _acceptance(self, callback):
        """Coordinate a final physical check without one rank leaving alone."""
        error = None
        accepted = False
        try:
            accepted = callback()
            if not isinstance(accepted, (bool, np.bool_)):
                raise TypeError("Coupled acceptance must return a Boolean.")
        except BaseException as exc:
            error = exc
        if self.comm.size == 1:
            if error is not None:
                raise error
            return bool(accepted)
        errors = self.comm.allgather(None if error is None else f"{type(error).__name__}: {error}")
        if any(message is not None for message in errors):
            message = next(message for message in errors if message is not None)
            raise RuntimeError(f"AFM-COUPLING-004: physical acceptance failed on a rank: {message}") from error
        return bool(self.comm.allreduce(bool(accepted), op=MPI.LAND))
