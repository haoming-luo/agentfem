# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Linear algebra solver helpers for finite-element problems."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
import time
from typing import TYPE_CHECKING

import numpy as np
from mpi4py import MPI

from dolfinx import fem

from . import steps as step_controls
from ._affine_equilibrium import solve_serial_affine_equilibrium
from .events import SolveEvent

if TYPE_CHECKING:
    from .backends._newton import SerialNewtonInfo


def __getattr__(name):
    # Compatibility for callers inspecting the underlying PETSc bindings.
    if name == "PETSc":
        from petsc4py import PETSc
        return PETSc
    if name == "fem_petsc":
        import dolfinx.fem.petsc as fem_petsc
        return fem_petsc
    raise AttributeError(name)


def _positive_finite(value):
    return (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            and isfinite(value) and value > 0)


def _positive_integer(value):
    return (isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_)) and value > 0)


@dataclass(frozen=True)
class LinearStart:
    """Explicitly request a residual-checked static solve.

    Use LinearStart() for zero free degrees of freedom or supply a field
    in the target space and the stable identity of its source. No neural
    runtime is required. Retry from zero is opt-in and numerical only.
    """

    initial_guess: object | None = None
    source: str | None = None
    retry_from_zero: bool = False


@dataclass(frozen=True)
class LinearSolverOptions:
    """PETSc KSP options for a linear solve."""

    ksp_type: str = "preonly"
    pc_type: str = "lu"
    rtol: float | None = None
    atol: float | None = None
    max_it: int | None = None
    factor_solver_type: str | None = None
    error_if_not_converged: bool = True
    mpc_assembly: str = "native"
    preconditioner_reuse: str = "none"

    def __post_init__(self) -> None:
        if self.mpc_assembly not in {"native", "algebraic"}:
            raise ValueError("mpc_assembly must be native or algebraic.")
        if self.rtol is not None and not _positive_finite(self.rtol):
            raise ValueError("LinearSolverOptions.rtol must be finite and positive.")
        if self.atol is not None and not _positive_finite(self.atol):
            raise ValueError("LinearSolverOptions.atol must be finite and positive.")
        if self.max_it is not None and not _positive_integer(self.max_it):
            raise ValueError("LinearSolverOptions.max_it must be a positive integer.")
        if self.preconditioner_reuse not in ("none", "adaptive"):
            raise ValueError("preconditioner_reuse must be none or adaptive.")
        if self.preconditioner_reuse == "adaptive" and (
            self.ksp_type != "gmres" or self.pc_type not in {"lu", "ilu"}
            or self.rtol is None or self.atol is None or self.max_it is None
        ):
            raise ValueError(
                "Adaptive preconditioning requires GMRES with LU/ILU and "
                "explicit rtol, atol and max_it."
            )
        factor_pc_types = {"lu", "cholesky", "ilu", "icc"}
        if (
            self.factor_solver_type is not None
            and self.pc_type.lower() not in factor_pc_types
        ):
            raise ValueError(
                "factor_solver_type requires a factorization preconditioner: "
                f"pc_type must be one of {sorted(factor_pc_types)}."
            )

    def summary(self) -> dict[str, object]:
        """Return an inspectable solver-policy record."""

        record = {
            "kind": "linear_solver_options",
            "mpc_assembly": self.mpc_assembly,
            "ksp_type": self.ksp_type,
            "pc_type": self.pc_type,
            "rtol": self.rtol,
            "atol": self.atol,
            "max_it": self.max_it,
            "factor_solver_type": self.factor_solver_type,
            "error_if_not_converged": self.error_if_not_converged,
        }
        if self.preconditioner_reuse != "none":
            record["preconditioner_reuse"] = self.preconditioner_reuse
        return record

    def _require_unmanaged_preconditioner(self) -> None:
        """Raw KSP/SNES adapters cannot silently discard a managed policy."""
        if self.preconditioner_reuse != "none":
            raise NotImplementedError(
                "AFM-LINEAR-REUSE: adaptive preconditioning requires the "
                "serial affine Newton correction owner; this adapter does "
                "not enforce its true-residual and rebuild contract."
            )

    def petsc_options(self) -> dict[str, object]:
        """Return the namespaced PETSc options consumed by linear problems."""

        self._require_unmanaged_preconditioner()
        _require_petsc_package(self)
        values: dict[str, object] = {
            "ksp_type": self.ksp_type,
            "pc_type": self.pc_type,
            "ksp_error_if_not_converged": False,
        }
        if self.rtol is not None:
            values["ksp_rtol"] = self.rtol
        if self.atol is not None:
            values["ksp_atol"] = self.atol
        if self.max_it is not None:
            values["ksp_max_it"] = self.max_it
        if self.factor_solver_type is not None:
            values["pc_factor_mat_solver_type"] = self.factor_solver_type
        return values


def direct_solver(*, package: str | None = None) -> LinearSolverOptions:
    """Create a direct linear-solver policy without PETSc option names.

    Experimental package="nvidia_cudss" selects single-rank FP64 GPU LU
    for linear systems and supported Newton corrections. Requires nvmath and
    cuDSS. Omit the package for the default CPU solver.
    """

    return LinearSolverOptions(
        ksp_type="preonly",
        pc_type="lu",
        factor_solver_type=package,
    )


@dataclass(frozen=True)
class NonlinearSolverOptions:
    """PETSc SNES/KSP policy for nonlinear finite-element solves."""

    snes_type: str = "newtonls"
    rtol: float = 1.0e-8
    atol: float = 1.0e-10
    max_it: int = 50
    line_search_type: str | None = "bt"
    ksp_type: str = "preonly"
    pc_type: str = "lu"
    factor_solver_type: str | None = None
    error_if_not_converged: bool = True
    ksp_rtol: float | None = None
    ksp_atol: float | None = None
    ksp_max_it: int | None = None

    def __post_init__(self) -> None:
        if not _positive_finite(self.rtol) or not _positive_finite(self.atol):
            raise ValueError("Nonlinear solver tolerances must be finite and positive.")
        if not _positive_integer(self.max_it):
            raise ValueError("NonlinearSolverOptions.max_it must be a positive integer.")
        LinearSolverOptions(ksp_type=self.ksp_type, pc_type=self.pc_type,
                            rtol=self.ksp_rtol, atol=self.ksp_atol,
                            max_it=self.ksp_max_it, factor_solver_type=self.factor_solver_type)

    def petsc_options(self) -> dict[str, object]:
        _require_petsc_package(self)
        options: dict[str, object] = {
            "snes_type": self.snes_type,
            "snes_rtol": self.rtol,
            "snes_atol": self.atol,
            "snes_max_it": self.max_it,
            "snes_error_if_not_converged": self.error_if_not_converged,
            "ksp_type": self.ksp_type,
            "pc_type": self.pc_type,
        }
        if self.line_search_type is not None:
            options["snes_linesearch_type"] = self.line_search_type
        if self.factor_solver_type is not None:
            options["pc_factor_mat_solver_type"] = self.factor_solver_type
        for name in ("ksp_rtol", "ksp_atol", "ksp_max_it"):
            value = getattr(self, name)
            if value is not None:
                options[name] = value
        return options

    def summary(self) -> dict[str, object]:
        record = {
            "kind": "nonlinear_solver_options",
            "snes_type": self.snes_type,
            "rtol": self.rtol,
            "atol": self.atol,
            "max_it": self.max_it,
            "line_search_type": self.line_search_type,
            "ksp_type": self.ksp_type,
            "pc_type": self.pc_type,
            "factor_solver_type": self.factor_solver_type,
            "error_if_not_converged": self.error_if_not_converged,
        }
        for name in ("ksp_rtol", "ksp_atol", "ksp_max_it"):
            value = getattr(self, name)
            if value is not None:
                record[name] = value
        return record


@dataclass(frozen=True)
class NewtonSolverOptions:
    """Common Newton policy with explicit backend-specific search boundaries.

    Search reduction/minimum tune AgentFEM's bounded native Newton loops;
    SNES retains its own default backtracking rule and rejects custom values.
    """

    relative_tolerance: float = 1.0e-8
    absolute_tolerance: float = 1.0e-9
    maximum_iterations: int = 30
    line_search: str | None = "backtracking"
    line_search_reduction: float = 0.5
    minimum_step_length: float = 1.0 / 128.0
    linear_solver: LinearSolverOptions = field(default_factory=direct_solver)
    error_if_not_converged: bool = True

    def __post_init__(self) -> None:
        if not _positive_finite(self.relative_tolerance) or not _positive_finite(self.absolute_tolerance):
            raise ValueError("Newton tolerances must be finite and positive.")
        if not _positive_integer(self.maximum_iterations):
            raise ValueError("Newton maximum_iterations must be a positive integer.")
        if not isinstance(self.linear_solver, LinearSolverOptions):
            raise TypeError("Newton linear_solver must be LinearSolverOptions.")
        selected = (
            None
            if self.line_search is None
            else str(self.line_search).lower().replace("-", "_").strip()
        )
        selected = {
            "bt": "backtracking",
            "backtrack": "backtracking",
            "none": None,
            "off": None,
        }.get(selected, selected)
        if selected not in {None, "backtracking", "basic", "directional_work"}:
            raise ValueError(
                "Newton line_search must be 'backtracking', 'directional_work', 'basic', or None."
            )
        if not _positive_finite(self.line_search_reduction) or self.line_search_reduction >= 1.0:
            raise ValueError("Newton line_search_reduction must lie in (0, 1).")
        if not _positive_finite(self.minimum_step_length) or self.minimum_step_length > 1.0:
            raise ValueError("Newton minimum_step_length must lie in (0, 1].")
        object.__setattr__(self, "line_search", selected)

    def require_residual_search(self) -> None:
        """Reject direction-based search on providers with a separate nonlinear loop."""
        if self.line_search == "directional_work":
            raise NotImplementedError(
                "AFM-SOLVER-SEARCH: directional_work requires the native residual/tangent "
                "Newton loop (e.g. small-strain J2) or free section Newton."
            )

    def for_snes(self) -> NonlinearSolverOptions:
        """Translate this policy to the DOLFINx/PETSc SNES path."""

        self.require_residual_search()
        self.linear_solver._require_unmanaged_preconditioner()
        _require_petsc_package(self.linear_solver)
        if self.line_search == "backtracking" and (
            self.line_search_reduction != 0.5 or self.minimum_step_length != 1.0 / 128.0
        ):
            raise NotImplementedError(
                "AFM-SOLVER-SNES-SEARCH: customized line_search_reduction and "
                "minimum_step_length belong to the native Newton route; "
                "this SNES adapter cannot silently discard them."
            )
        linear = self.linear_solver
        return NonlinearSolverOptions(
            rtol=self.relative_tolerance,
            atol=self.absolute_tolerance,
            max_it=self.maximum_iterations,
            line_search_type={
                None: "basic",
                "backtracking": "bt",
                "basic": "basic",
            }[self.line_search],
            ksp_type=linear.ksp_type,
            pc_type=linear.pc_type,
            factor_solver_type=linear.factor_solver_type,
            ksp_rtol=linear.rtol,
            ksp_atol=linear.atol,
            ksp_max_it=linear.max_it,
            error_if_not_converged=self.error_if_not_converged,
        )

    def for_affine_reduction(self) -> "AffineNewtonOptions":
        """Translate this policy to the affine-reduction Newton path."""

        self.require_residual_search()
        linear = self.linear_solver
        return AffineNewtonOptions(
            rtol=self.relative_tolerance,
            atol=self.absolute_tolerance,
            max_it=self.maximum_iterations,
            line_search_reduction=self.line_search_reduction,
            line_search_minimum=(
                self.minimum_step_length if self.line_search == "backtracking" else 1.0
            ),
            ksp_type=linear.ksp_type,
            pc_type=linear.pc_type,
            ksp_rtol=1.0e-10 if linear.rtol is None else float(linear.rtol),
            ksp_atol=linear.atol,
            ksp_max_it=1000 if linear.max_it is None else int(linear.max_it),
            factor_solver_type=linear.factor_solver_type,
            error_if_not_converged=self.error_if_not_converged,
            line_search=self.line_search or "basic",
            preconditioner_reuse=linear.preconditioner_reuse,
        )

    def summary(self) -> dict[str, object]:
        record = {
            "kind": "newton_solver",
            "relative_tolerance": self.relative_tolerance,
            "absolute_tolerance": self.absolute_tolerance,
            "maximum_iterations": self.maximum_iterations,
            "line_search": self.line_search,
            "line_search_reduction": self.line_search_reduction,
            "minimum_step_length": self.minimum_step_length,
            "linear_solver": self.linear_solver.summary(),
            "error_if_not_converged": self.error_if_not_converged,
        }
        if self.line_search is None:
            # Distinguish explicit no-search from legacy SNES backend-default
            # behavior in checkpoint identity; backtracking identities stay put.
            record["resolved_line_search"] = "basic"
        if any(getattr(self.linear_solver, name) is not None
               for name in ("rtol", "atol", "max_it")):
            record["linear_tolerance_transport"] = "explicit.v1"
        return record


def newton(
    *,
    relative_tolerance: float = 1.0e-8,
    absolute_tolerance: float = 1.0e-9,
    maximum_iterations: int = 30,
    line_search: str | None = "backtracking",
    linear_solver: LinearSolverOptions | None = None,
    error_if_not_converged: bool = True,
) -> NewtonSolverOptions:
    """Create a Newton policy. Default: residual-norm backtracking.

    Native small-strain J2 and free section solves can select
    line_search="directional_work" to reduce absolute residual work along
    the current Newton direction, even if local force redistribution raises
    the residual norm. Zero initial work falls back to norm backtracking.
    Convergence always requires the original residual tolerance.
    """

    return NewtonSolverOptions(
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        maximum_iterations=maximum_iterations,
        line_search=line_search,
        linear_solver=(direct_solver() if linear_solver is None else linear_solver),
        error_if_not_converged=error_if_not_converged,
    )


@dataclass(frozen=True)
class NonlinearSolveInfo:
    """Convergence evidence returned by a PETSc SNES solve."""

    converged_reason: int
    iterations: int
    function_norm: float

    @property
    def converged(self) -> bool:
        return self.converged_reason > 0

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "nonlinear_solve_info",
            "converged": self.converged,
            "converged_reason": self.converged_reason,
            "iterations": self.iterations,
            "function_norm": self.function_norm,
        }


@dataclass(frozen=True)
class AffineNewtonOptions:
    """Newton policy for an affine-reduced nonlinear equilibrium path."""

    rtol: float = 1.0e-8
    atol: float = 1.0e-9
    max_it: int = 30
    line_search_reduction: float = 0.5
    line_search_minimum: float = 1.0 / 128.0
    ksp_type: str = "preonly"
    pc_type: str = "lu"
    ksp_rtol: float = 1.0e-10
    ksp_max_it: int = 1000
    factor_solver_type: str | None = "mumps"
    error_if_not_converged: bool = True
    line_search: str = "backtracking"
    ksp_atol: float | None = None
    preconditioner_reuse: str = "none"

    def __post_init__(self) -> None:
        if not _positive_finite(self.rtol) or not _positive_finite(self.atol):
            raise ValueError("Affine Newton tolerances must be finite and positive.")
        if not _positive_integer(self.max_it):
            raise ValueError("AffineNewtonOptions.max_it must be a positive integer.")
        if not _positive_finite(self.line_search_reduction) or self.line_search_reduction >= 1.0:
            raise ValueError("line_search_reduction must lie between zero and one.")
        if not _positive_finite(self.line_search_minimum) or self.line_search_minimum > 1.0:
            raise ValueError("line_search_minimum must lie in (0, 1].")
        if not _positive_finite(self.ksp_rtol) or not _positive_integer(self.ksp_max_it):
            raise ValueError("Affine Newton KSP tolerances must be positive.")
        if self.ksp_atol is not None and not _positive_finite(self.ksp_atol):
            raise ValueError("Affine Newton KSP absolute tolerance must be finite and positive.")
        if self.line_search not in {"backtracking", "basic"}:
            raise ValueError("Affine Newton line_search must be 'backtracking' or 'basic'.")
        _ = self.linear_options  # validate the transported linear execution policy

    @property
    def linear_options(self) -> LinearSolverOptions:
        return LinearSolverOptions(
            ksp_type=self.ksp_type,
            pc_type=self.pc_type,
            rtol=self.ksp_rtol,
            atol=self.ksp_atol,
            max_it=self.ksp_max_it,
            factor_solver_type=self.factor_solver_type,
            preconditioner_reuse=self.preconditioner_reuse,
        )

    def summary(self) -> dict[str, object]:
        record = {
            "kind": "affine_newton_options",
            "rtol": self.rtol,
            "atol": self.atol,
            "max_it": self.max_it,
            "line_search_reduction": self.line_search_reduction,
            "line_search_minimum": self.line_search_minimum,
            "linear_solver": self.linear_options.summary(),
            "error_if_not_converged": self.error_if_not_converged,
        }
        if self.line_search != "backtracking":
            record["line_search"] = self.line_search
        return record


@dataclass(frozen=True)
class AffineLoadIncrementInfo:
    """Convergence evidence for one macroscopic load increment."""

    load_factor: float
    converged: bool
    iterations: int
    initial_residual_norm: float
    residual_norm: float
    accepted_step_lengths: tuple[float, ...]
    reduced_dofs: int
    equation_mismatch: float
    increment: int = 0
    attempt: int = 1
    start_load_factor: float = 0.0
    message: str = ""
    checks: dict[str, object] = field(default_factory=dict)
    total_seconds: float = 0.0
    linear_solve_calls: int = 0
    linear_iterations: int = 0
    linear_converged_reasons: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "increment": self.increment,
            "attempt": self.attempt,
            "start_load_factor": self.start_load_factor,
            "load_factor": self.load_factor,
            "increment_size": self.load_factor - self.start_load_factor,
            "converged": self.converged,
            "iterations": self.iterations,
            "initial_residual_norm": _finite_or_none(self.initial_residual_norm),
            "residual_norm": _finite_or_none(self.residual_norm),
            "accepted_step_lengths": self.accepted_step_lengths,
            "reduced_dofs": self.reduced_dofs,
            "equation_mismatch": self.equation_mismatch,
            "message": self.message,
            "checks": dict(self.checks),
            "total_seconds": self.total_seconds,
            "linear_solve_calls": self.linear_solve_calls,
            "linear_iterations": self.linear_iterations,
            "linear_converged_reasons": self.linear_converged_reasons,
        }

    @classmethod
    def from_dict(cls, record: dict[str, object]) -> "AffineLoadIncrementInfo":
        """Restore one accepted or attempted increment from checkpoint evidence."""

        return cls(
            load_factor=float(record["load_factor"]),
            converged=bool(record["converged"]),
            iterations=int(record["iterations"]),
            initial_residual_norm=_none_as_nan(record.get("initial_residual_norm")),
            residual_norm=_none_as_nan(record.get("residual_norm")),
            accepted_step_lengths=tuple(
                float(value) for value in record.get("accepted_step_lengths", ())
            ),
            reduced_dofs=int(record["reduced_dofs"]),
            equation_mismatch=float(record["equation_mismatch"]),
            increment=int(record.get("increment", 0)),
            attempt=int(record.get("attempt", 1)),
            start_load_factor=float(record.get("start_load_factor", 0.0)),
            message=str(record.get("message", "")),
            checks=dict(record.get("checks", {})),
            total_seconds=float(record.get("total_seconds", 0.0)),
            linear_solve_calls=int(record.get("linear_solve_calls", 0)),
            linear_iterations=int(record.get("linear_iterations", 0)),
            linear_converged_reasons=tuple(
                int(value) for value in record.get("linear_converged_reasons", ())
            ),
        )


@dataclass(frozen=True)
class AffineLoadPathInfo:
    """Convergence evidence for an incrementally applied affine constraint."""

    increments: tuple[AffineLoadIncrementInfo, ...]
    attempts: tuple[AffineLoadIncrementInfo, ...] = ()
    incrementation: object | None = None
    target_factor: float = 1.0
    next_increment_size: float | None = None

    @property
    def converged(self) -> bool:
        return (
            bool(self.increments)
            and all(step.converged for step in self.increments)
            and abs(self.increments[-1].load_factor - self.target_factor) <= 1.0e-12
        )

    @property
    def completed_step(self) -> bool:
        """Whether the complete normalized path, rather than a pause, finished."""

        return self.converged and abs(self.target_factor - 1.0) <= 1.0e-12

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "affine_nonlinear_load_path",
            "converged": self.converged,
            "completed_step": self.completed_step,
            "target_factor": self.target_factor,
            "accepted_factor": (
                0.0 if not self.increments else self.increments[-1].load_factor
            ),
            "next_increment_size": self.next_increment_size,
            "accepted_increment_count": len(self.increments),
            "attempt_count": len(self.attempts),
            "incrementation": (
                None if self.incrementation is None else self.incrementation.summary()
            ),
            "increments": [step.as_dict() for step in self.increments],
            "attempts": [step.as_dict() for step in self.attempts],
        }


def _require_petsc_package(options):
    from .backends._cudss import uses_cuda

    if uses_cuda(options):
        raise NotImplementedError(
            "nvidia_cudss requires a supported single-rank assembled system. "
            "This procedure requests a PETSc KSP."
        )


def create_ksp(comm, options: LinearSolverOptions | None = None):
    """Create and configure a PETSc KSP object."""

    _require_petsc_package(options)
    from petsc4py import PETSc
    options = options or LinearSolverOptions()
    options._require_unmanaged_preconditioner()
    ksp = PETSc.KSP().create(comm)
    try:
        ksp.setType(options.ksp_type)
        pc = ksp.getPC()
        pc.setType(options.pc_type)
        if options.factor_solver_type is not None:
            pc.setFactorSolverType(options.factor_solver_type)
        if (
            options.rtol is not None
            or options.atol is not None
            or options.max_it is not None
        ):
            ksp.setTolerances(
                rtol=options.rtol,
                atol=options.atol,
                max_it=options.max_it,
            )
    except BaseException:
        ksp.destroy()
        raise
    return ksp


def _attach_elasticity_rigid_near_nullspace(matrix, displacement_space):
    """Give GAMG reference rigid modes for a blocked 3D displacement matrix.

    This affects only the preconditioner, not the assembled Operator or its
    converged solution. An incompatible layout leaves the existing PETSc path
    untouched. Keep the coordinate buffer and PETSc objects alive with the
    owning nonlinear Step for the matrix's lifetime.
    """

    from petsc4py import PETSc
    dofmap = displacement_space.dofmap
    if (
        displacement_space.mesh.geometry.dim != 3
        or dofmap.index_map_bs != 3
        or matrix.getBlockSize() != 3
    ):
        return None
    coordinates = np.ascontiguousarray(
        displacement_space.tabulate_dof_coordinates()[
            :dofmap.index_map.size_local
        ],
        dtype=PETSc.ScalarType,
    )
    if coordinates.shape != (dofmap.index_map.size_local, 3) or (
        matrix.getLocalSize()[0] != coordinates.size
    ) or not np.all(np.isfinite(coordinates)):
        return None
    coordinate_vector = PETSc.Vec().createWithArray(
        coordinates.ravel(), bsize=3, comm=displacement_space.mesh.comm,
    )
    modes = PETSc.NullSpace().createRigidBody(coordinate_vector)
    matrix.setNearNullSpace(modes)
    return coordinates, coordinate_vector, modes


@dataclass(frozen=True)
class LinearSolveInfo:
    """PETSc KSP convergence evidence for one linear system solve."""

    converged_reason: int
    iterations: int
    residual_norm: float
    ksp_type: str | None = None
    pc_type: str | None = None
    factor_solver_type: str | None = None

    @property
    def converged(self) -> bool:
        return self.converged_reason > 0

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "linear_solve_info",
            **({"backend": "petsc", "ksp_type": self.ksp_type, "pc_type": self.pc_type,
                "factor_solver_type": self.factor_solver_type} if self.ksp_type else {}),
            "converged": self.converged,
            "converged_reason": self.converged_reason,
            "iterations": self.iterations,
            "residual_norm": self.residual_norm,
        }


def _linear_info(ksp):
    """Record the configured KSP after solve, including runtime option overrides."""
    reason = int(ksp.getConvergedReason())
    pc = ksp.getPC()
    pc_type = pc.getType()
    return LinearSolveInfo(
        converged_reason=reason,
        iterations=int(ksp.getIterationNumber()),
        residual_norm=float(ksp.getResidualNorm()),
        ksp_type=ksp.getType(), pc_type=pc_type,
        factor_solver_type=pc.getFactorSolverType() if pc_type in {"lu", "cholesky"} else None,
    )


class PreparedLinearProblem:
    """A linear problem whose constant matrix and KSP are assembled once.

    This lifecycle is intended for first-order transient and parameter-update
    loops where the bilinear form, constrained dof set, and solver policy stay
    fixed while coefficients in the right-hand side change. Boundary values
    may change, but their constrained dof locations must remain unchanged.

    ``bc_assembly="matrix_elimination"`` caches an unconstrained matrix for
    boundary lifting via sparse matrix-vector products. It trades an extra
    matrix allocation for avoiding repeated element integration, and requires
    full-space boundary conditions. The default ``lifting`` is unchanged.
    """

    def __init__(
        self,
        bilinear_form,
        linear_form,
        solution,
        *,
        bcs=None,
        bc_assembly: str = "lifting",
        options: LinearSolverOptions | None = None,
    ):
        from petsc4py import PETSc
        import dolfinx.fem.petsc as fem_petsc
        if bc_assembly not in {"lifting", "matrix_elimination"}:
            raise ValueError("bc_assembly must be lifting or matrix_elimination")
        self.bc_assembly = bc_assembly
        self._lifting_matrix = None
        self._prescribed = None
        self._boundary_action = None
        self.matrix = self.ksp = None
        self._checked = None
        self._checked_record = None
        self._closed = False
        self.bilinear_form = (
            bilinear_form
            if hasattr(bilinear_form, "_cpp_object")
            else fem.form(bilinear_form)
        )
        self.linear_form = (
            linear_form
            if hasattr(linear_form, "_cpp_object")
            else fem.form(linear_form)
        )
        self.solution = solution
        self.bcs = [] if bcs is None else list(bcs)
        self.options = options or LinearSolverOptions()
        try:
            if bc_assembly == "matrix_elimination":
                V = solution.function_space
                if any(bc.function_space != V._cpp_object for bc in self.bcs):
                    raise ValueError(
                        "Matrix elimination requires full-space boundary conditions"
                    )
                self._lifting_matrix = fem_petsc.assemble_matrix(self.bilinear_form)
                self._lifting_matrix.assemble()
                self.matrix = self._lifting_matrix.copy()
                bs = int(V.dofmap.index_map_bs)
                start = int(V.dofmap.index_map.local_range[0]) * bs
                owned = [bc.dof_indices()[0][: bc.dof_indices()[1]] for bc in self.bcs]
                rows = (
                    np.unique(np.concatenate(owned)).astype(PETSc.IntType) + start
                    if owned
                    else np.empty(0, dtype=PETSc.IntType)
                )
                self.matrix.zeroRowsColumns(rows, diag=1.0)
                self._prescribed = solution.x.petsc_vec.duplicate()
                self._boundary_action = solution.x.petsc_vec.duplicate()
            else:
                self.matrix = fem_petsc.assemble_matrix(self.bilinear_form, bcs=self.bcs)
                self.matrix.assemble()
            self.ksp = create_ksp(self.matrix.comm, self.options)
            self.ksp.setOperators(self.matrix)
        except BaseException as original:
            # A failed constructor cannot be closed by its caller. Release
            # every allocation already owned, including partial lifting setup.
            try:
                self.close()
            except Exception as cleanup:
                raise original from cleanup
            raise
        self.last_solve_info: LinearSolveInfo | None = None
        self.solve_count = 0
        self.matrix_assembly_count = 1
        self.rhs_assembly_count = 0

    @property
    def closed(self) -> bool:
        """Whether this prepared numerical allocation has been released."""

        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("PreparedLinearProblem is closed.")

    def _assemble_rhs(self):
        from petsc4py import PETSc
        import dolfinx.fem.petsc as fem_petsc
        vector = fem_petsc.assemble_vector(self.linear_form)
        self.rhs_assembly_count += 1
        try:
            if self.bc_assembly == "matrix_elimination":
                vector.ghostUpdate(
                    addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE
                )
                self._prescribed.set(0.0)
                fem_petsc.set_bc(self._prescribed, self.bcs)
                # Cached A*g replaces repeated cell integration. Global norm
                # makes the homogeneous shortcut collective and MPI-safe.
                if self._prescribed.norm() != 0.0:
                    self._lifting_matrix.mult(self._prescribed, self._boundary_action)
                    vector.axpy(-1.0, self._boundary_action)
            else:
                fem_petsc.apply_lifting(vector, [self.bilinear_form], [self.bcs])
                vector.ghostUpdate(
                    addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE
                )
            fem_petsc.set_bc(vector, self.bcs)
            return vector
        except BaseException:
            vector.destroy()
            raise

    def solve(self):
        """Assemble the current right-hand side and reuse the prepared solve."""

        self._require_open()
        self.last_solve_info = self._checked_record = None
        vector = self._assemble_rhs()
        try:
            solution_vector = self.solution.x.petsc_vec
            # NumPy writes do not advance PETSc state. Invalidate cached norms
            # before a zero-RHS shortcut can retain an old nonzero solution.
            solution_vector.stateIncrease()
            self.ksp.solve(vector, solution_vector)
            self.solution.x.scatter_forward()
            info = _linear_info(self.ksp)
        finally:
            vector.destroy()
        self.last_solve_info = info
        self.solve_count += 1
        if not info.converged and self.options.error_if_not_converged:
            _raise_linear_failure(info)
        return self.solution

    def solve_checked(self, *, initial_guess=None, source=None, retry_from_zero=False):
        """Solve from a field in this exact space, or from zero free dofs.

        Experimental CG/GMRES path with explicit tolerances and iteration
        limit. Every rank must enter. Both starts impose today's Dirichlet
        data, then solve the same lifted system. The guess is not an answer:
        require a positive KSP reason and an independently recomputed residual
        at most max(atol, rtol * norm(rhs)). Rejection always raises and
        preserves the last solution. Only an explicitly authorized numerical
        retry may consume a second iteration budget. See summary() for both
        attempts; source identifies the seed's origin, not an accuracy claim.
        """
        from ._checked_linear import CheckedSolve, validate

        self._require_open()
        self.last_solve_info = self._checked_record = None
        validate(self, initial_guess, source, retry_from_zero)
        if self._checked is None:
            self._checked = CheckedSolve(self.matrix, self.options, self.solution)
        vector = self._assemble_rhs()
        try:
            self._checked_record = {
                "source": source,
                "accepted": False,
                "attempts": [],
                "retry_from_zero": retry_from_zero,
                "criterion": "unpreconditioned_l2_rhs",
                "pc_side": "right" if self.options.ksp_type == "gmres" else "left",
            }
            info = self._checked.run(self, vector, initial_guess, retry_from_zero)
        finally:
            vector.destroy()
        self.last_solve_info = info
        self.solve_count += 1
        return self.solution

    def refresh_matrix(self) -> None:
        """Reassemble after bilinear coefficients change; keep topology and BC dofs fixed.

        RHS-only or prescribed-value changes need no refresh. Mesh, space or
        constrained-dof changes require a new prepared problem.
        A failed reassembly closes this owner: a partially modified operator
        must not be used by a later solve.
        """
        from petsc4py import PETSc
        import dolfinx.fem.petsc as fem_petsc
        self._require_open()
        self.last_solve_info = self._checked_record = None
        try:
            if self.bc_assembly == "matrix_elimination":
                self._lifting_matrix.zeroEntries()
                fem_petsc.assemble_matrix(self._lifting_matrix, self.bilinear_form)
                self._lifting_matrix.assemble()
                self.matrix.zeroEntries()
                self.matrix.axpy(1.0, self._lifting_matrix)
                start, _ = self.matrix.getOwnershipRange()
                owned = [bc.dof_indices()[0][: bc.dof_indices()[1]] for bc in self.bcs]
                rows = (
                    np.unique(np.concatenate(owned)).astype(PETSc.IntType) + start
                    if owned
                    else np.empty(0, dtype=PETSc.IntType)
                )
                self.matrix.zeroRowsColumns(rows, diag=1.0)
            else:
                self.matrix.zeroEntries()
                fem_petsc.assemble_matrix(self.matrix, self.bilinear_form, bcs=self.bcs)
                self.matrix.assemble()
            self.ksp.setOperators(self.matrix)
            if self._checked is not None:
                self._checked.ksp.setOperators(self.matrix)
        except BaseException as original:
            try:
                self.close()
            except Exception as cleanup:
                raise original from cleanup
            raise
        self.matrix_assembly_count += 1

    def summary(self) -> dict[str, object]:
        from copy import deepcopy

        return {
            "kind": "prepared_linear_problem",
            "matrix_reused": True,
            "matrix_assembly_count": self.matrix_assembly_count,
            "rhs_assembly_count": self.rhs_assembly_count,
            "bc_assembly": self.bc_assembly,
            "solve_count": int(self.solve_count),
            "solver": self.options.summary(),
            **(
                {"checked_solve": deepcopy(self._checked_record)}
                if self._checked_record is not None else {}
            ),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
        }

    def close(self) -> None:
        """Release PETSc resources deterministically."""

        if self._closed:
            return
        ksp = self.ksp
        matrix = self.matrix
        self.ksp = None
        self.matrix = None
        self._closed = True
        first_error = None
        resources = (
            self._checked,
            ksp,
            matrix,
            self._lifting_matrix,
            self._prescribed,
            self._boundary_action,
        )
        self._lifting_matrix = self._prescribed = self._boundary_action = None
        self._checked = None
        for resource in resources:
            if resource is None:
                continue
            try:
                resource.destroy()
            except Exception as exc:  # pragma: no cover - PETSc failure path
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def prepare_linear_problem(
    bilinear_form,
    linear_form,
    solution,
    *,
    bcs=None,
    bc_assembly: str = "lifting",
    options: LinearSolverOptions | None = None,
) -> PreparedLinearProblem:
    """Prepare one constant linear operator for repeated right-hand sides."""

    return PreparedLinearProblem(
        bilinear_form,
        linear_form,
        solution,
        bcs=bcs,
        bc_assembly=bc_assembly,
        options=options,
    )


class PreparedMPCLinearProblem:
    """Reusable linear solve lowered through one exact MPC provider.

    The object deliberately owns only the numerical lifecycle: compiled-form,
    PETSc allocation and KSP reuse, right-hand-side refresh, convergence
    evidence, and transfer from the augmented ``dolfinx_mpc`` function layout
    to the public solution. The current upstream backend reassembles matrix
    values on every solve; the summary states this explicitly.
    Constraint construction and physical dual recovery remain owned by the
    constraint provider.
    """

    def __init__(
        self,
        bilinear_form,
        linear_form,
        solution,
        constraint,
        *,
        bcs=None,
        options: LinearSolverOptions | None = None,
        petsc_options_prefix: str = "agentfem_mpc_linear_",
    ):
        try:
            import dolfinx_mpc
        except ImportError as exc:
            raise ImportError(
                "Exact MPC linear solves require optional `dolfinx_mpc`."
            ) from exc

        prefix = str(petsc_options_prefix).strip()
        if not prefix:
            raise ValueError("petsc_options_prefix must not be empty.")
        self.bilinear_form = bilinear_form
        self.linear_form = linear_form
        self.solution = solution
        self.constraint = constraint
        self.backend = getattr(constraint, "backend", constraint)
        if not _compatible_mpc_function_spaces(
            getattr(solution, "function_space", None),
            getattr(self.backend, "function_space", None),
        ):
            raise ValueError(
                "MPC solution and constraint must use compatible FunctionSpace "
                "layouts. Construct the constraint from the target field or space."
            )
        self.bcs = [] if bcs is None else [getattr(item, "bc", item) for item in bcs]
        _validate_mpc_bc_overlap(self.backend, self.bcs)
        self.options = options or LinearSolverOptions()
        self.petsc_options_prefix = prefix
        self.problem = dolfinx_mpc.LinearProblem(
            bilinear_form,
            linear_form,
            self.backend,
            bcs=self.bcs,
            petsc_options_prefix=prefix,
            petsc_options=_linear_petsc_options(self.options),
        )
        self.last_solve_info: LinearSolveInfo | None = None
        self.solve_count = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether this prepared numerical allocation has been released."""

        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("PreparedMPCLinearProblem is closed.")

    def solve(self):
        """Refresh the load, solve, backsubstitute, and copy owned DOFs."""

        self._require_open()
        self.last_solve_info = None
        solved = self.problem.solve()
        _copy_owned_function_values(self.solution, solved)
        solver = self.problem.solver
        info = _linear_info(solver)
        self.last_solve_info = info
        self.solve_count += 1
        if not info.converged and self.options.error_if_not_converged:
            _raise_linear_failure(info)
        return self.solution

    def summary(self) -> dict[str, object]:
        constraint_summary = getattr(self.constraint, "summary", None)
        return {
            "kind": "prepared_mpc_linear_problem",
            "matrix_allocation_reused": True,
            "matrix_values_reassembled": True,
            "solve_count": int(self.solve_count),
            "num_bcs": len(self.bcs),
            "constraint": (
                constraint_summary()
                if callable(constraint_summary)
                else type(self.constraint).__name__
            ),
            "solver": self.options.summary(),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
        }

    def close(self) -> None:
        """Release the owned distributed PETSc allocation exactly once.

        The constraint graph and public solution are borrowed and remain
        usable.  Only the KSP, matrices, and work vectors allocated by the
        upstream ``dolfinx_mpc.LinearProblem`` are destroyed.  Clearing each
        handle before destruction also keeps its later Python finalizer from
        revisiting a released collective PETSc object.
        """

        if self._closed:
            return
        problem = self.problem
        self.problem = None
        self._closed = True
        _destroy_dolfinx_linear_problem(problem)

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def _destroy_dolfinx_linear_problem(problem) -> None:
    """Close one upstream linear problem without stealing borrowed assets.

    This narrow compatibility seam is shared by reusable ordinary, MPC, and
    real-block problem owners.  Keep the DOLFINx-version-sensitive ownership
    list here instead of copying it into each numerical backend.
    """

    native_close = getattr(problem, "close", None)
    if callable(native_close):
        native_close()
        return

    # DOLFINx 0.11 owns precisely these PETSc handles and releases them in
    # this order from LinearProblem.__del__.  Do not destroy ``u``, forms, or
    # ``_mpc``: those are public/borrowed scientific objects.
    first_error = None
    for name in ("_solver", "_A", "_b", "_x", "_P_mat"):
        value = getattr(problem, name, None)
        setattr(problem, name, None)
        if value is None:
            continue
        try:
            value.destroy()
        except Exception as exc:  # pragma: no cover - PETSc failure path
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error


def prepare_mpc_linear_problem(
    bilinear_form,
    linear_form,
    solution,
    constraint,
    *,
    bcs=None,
    options: LinearSolverOptions | None = None,
    petsc_options_prefix: str = "agentfem_mpc_linear_",
) -> PreparedMPCLinearProblem:
    """Prepare one exact-MPC operator for repeated right-hand sides."""

    if options is not None and options.mpc_assembly == "algebraic":
        from .backends._mpc_algebraic import PreparedAlgebraicMPCLinearProblem
        return PreparedAlgebraicMPCLinearProblem(
            bilinear_form, linear_form, solution, constraint, bcs=bcs,
            options=options, petsc_options_prefix=petsc_options_prefix)

    return PreparedMPCLinearProblem(
        bilinear_form,
        linear_form,
        solution,
        constraint,
        bcs=bcs,
        options=options,
        petsc_options_prefix=petsc_options_prefix,
    )


def solve_mpc_linear_problem(
    bilinear_form,
    linear_form,
    solution,
    constraint,
    *,
    bcs=None,
    options: LinearSolverOptions | None = None,
    petsc_options_prefix: str = "agentfem_mpc_linear_",
    return_info: bool = False,
):
    """Solve one linear variational problem with an exact MPC backend."""

    problem = prepare_mpc_linear_problem(
        bilinear_form,
        linear_form,
        solution,
        constraint,
        bcs=bcs,
        options=options,
        petsc_options_prefix=petsc_options_prefix,
    )
    try:
        solved = problem.solve()
        info = problem.last_solve_info
        return (solved, info) if return_info else solved
    finally:
        problem.close()


def _linear_petsc_options(options: LinearSolverOptions) -> dict[str, object]:
    # Keep PETSc from raising before AgentFEM can retain a stable
    # LinearSolveInfo. The public policy is enforced immediately after solve.
    return options.petsc_options()


def _copy_owned_function_values(target, source) -> None:
    """Copy one distributed state without assuming equal ghost layouts."""

    target_map = target.function_space.dofmap
    source_map = source.function_space.dofmap
    target_owned = int(target_map.index_map.size_local * target_map.index_map_bs)
    source_owned = int(source_map.index_map.size_local * source_map.index_map_bs)
    if target_owned != source_owned:
        raise RuntimeError(
            "Cannot transfer MPC solution between different owned DOF layouts: "
            f"target={target_owned}, source={source_owned}."
        )
    target.x.array[:target_owned] = source.x.array[:source_owned]
    target.x.scatter_forward()


def _compatible_mpc_function_spaces(target, constrained) -> bool:
    """Compare public/original and MPC-cloned layouts without object identity."""

    if target is None or constrained is None:
        return False
    if target.mesh is not constrained.mesh:
        return False
    target_map = target.dofmap
    constrained_map = constrained.dofmap
    return bool(
        target_map.index_map_bs == constrained_map.index_map_bs
        and target_map.index_map.size_global == constrained_map.index_map.size_global
        and target_map.index_map.size_local == constrained_map.index_map.size_local
        and target.element == constrained.element
    )


def _validate_mpc_bc_overlap(backend, bcs) -> None:
    """Reject strong conditions added after MPC slave selection."""

    num_owned_slaves = int(getattr(backend, "num_local_slaves", 0))
    slaves = np.asarray(backend.slaves, dtype=np.int64).reshape(-1)[:num_owned_slaves]
    local_overlap = 0
    for bc in bcs:
        provider = getattr(bc, "dof_indices", None)
        if not callable(provider):
            raise TypeError("MPC bcs must be DOLFINx Dirichlet conditions.")
        indices, num_owned = provider()
        local_overlap += int(
            np.intersect1d(
                slaves,
                np.asarray(indices, dtype=np.int64).reshape(-1)[: int(num_owned)],
                assume_unique=False,
            ).size
        )
    comm = backend.function_space.mesh.comm
    global_overlap = int(comm.allreduce(local_overlap, op=MPI.SUM))
    if global_overlap:
        raise ValueError(
            "Dirichlet and MPC slave DOFs overlap. Rebuild the MPC with the "
            "same bcs passed to constraints.rectangular_periodic_mpc(...)."
        )


def solve_matrix_system(
    A,
    b,
    x,
    options: LinearSolverOptions | None = None,
    *,
    ksp=None,
    raise_on_failure: bool | None = None,
) -> LinearSolveInfo:
    """Solve ``A x = b`` and return explicit PETSc convergence evidence.

    A caller that repeatedly solves matrices with the same sparsity pattern
    may provide a configured ``ksp``.  AgentFEM then updates its operator but
    leaves the KSP/PC lifecycle with the caller.  The ordinary one-shot path
    remains unchanged and destroys the temporary KSP before returning.
    """

    selected = options or LinearSolverOptions()
    selected._require_unmanaged_preconditioner()
    selected_ksp = create_ksp(A.comm, selected) if ksp is None else ksp
    try:
        selected_ksp.setOperators(A)
        selected_ksp.solve(b, x)
        info = _linear_info(selected_ksp)
    finally:
        if ksp is None:
            selected_ksp.destroy()
    should_raise = (
        selected.error_if_not_converged
        if raise_on_failure is None
        else bool(raise_on_failure)
    )
    if not info.converged and should_raise:
        _raise_linear_failure(info)
    return info


def solve_linear_problem(
    bilinear_form,
    linear_form,
    solution,
    *,
    bcs=None,
    bc_assembly: str = "lifting",
    options: LinearSolverOptions | None = None,
    return_info: bool = False,
):
    """Assemble and solve a standard linear variational problem.

    Parameters
    ----------
    bilinear_form:
        Compiled form for the left-hand side.
    linear_form:
        Compiled form for the right-hand side.
    solution:
        DOLFINx function storing the solution.
    bcs:
        Optional list of strong Dirichlet boundary conditions.
    bc_assembly:
        ``lifting`` uses the usual element lifting. ``matrix_elimination``
        applies the identical Dirichlet elimination to the assembled matrix,
        avoiding a second element-kernel pass. Requires boundary conditions
        in the solution's full, non-mixed function space.
    options:
        PETSc KSP configuration.
    """

    from petsc4py import PETSc
    import dolfinx.fem.petsc as fem_petsc
    if bc_assembly not in {"lifting", "matrix_elimination"}:
        raise ValueError("bc_assembly must be lifting or matrix_elimination")
    bcs = [] if bcs is None else list(bcs)
    if bc_assembly == "matrix_elimination":
        V = solution.function_space
        if any(bc.function_space != V._cpp_object for bc in bcs):
            raise ValueError(
                "Matrix elimination requires full-space boundary conditions"
            )
        A = fem_petsc.assemble_matrix(bilinear_form)
        A.assemble()
        b = fem_petsc.assemble_vector(linear_form)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        prescribed = solution.x.petsc_vec.duplicate()
        prescribed.set(0.0)
        fem_petsc.set_bc(prescribed, bcs)
        bs = int(V.dofmap.index_map_bs)
        start = int(V.dofmap.index_map.local_range[0]) * bs
        owned = [bc.dof_indices()[0][: bc.dof_indices()[1]] for bc in bcs]
        rows = (
            np.unique(np.concatenate(owned)).astype(PETSc.IntType) + start
            if owned
            else np.empty(0, dtype=PETSc.IntType)
        )
        A.zeroRowsColumns(rows, diag=1.0, x=prescribed, b=b)
        prescribed.destroy()
    else:
        A = fem_petsc.assemble_matrix(bilinear_form, bcs=bcs)
        A.assemble()
        b = fem_petsc.assemble_vector(linear_form)
        fem_petsc.apply_lifting(b, [bilinear_form], [bcs])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(b, bcs)

    selected = options or LinearSolverOptions()
    info = solve_matrix_system(
        A,
        b,
        solution.x.petsc_vec,
        selected,
        raise_on_failure=False,
    )
    solution.x.scatter_forward()

    b.destroy()
    A.destroy()
    if not info.converged and selected.error_if_not_converged:
        _raise_linear_failure(info)
    return (solution, info) if return_info else solution


def _raise_linear_failure(info: LinearSolveInfo) -> None:
    from .diagnostics import ComputationalFailure, linear_failure_diagnostic

    raise ComputationalFailure(
        linear_failure_diagnostic(
            info.converged_reason, info.iterations, info.residual_norm
        ),
        "PETSc KSP did not converge: "
        f"reason={info.converged_reason}, iterations={info.iterations}, "
        f"residual_norm={info.residual_norm:.6g}.",
    )


def _variational_options(options):
    """Reserve AgentFEM-native corrections before converting to a SNES policy."""
    from dolfinx import has_petsc
    from .backends._cudss import uses_cuda

    if has_petsc and isinstance(options, NewtonSolverOptions) and not uses_cuda(options.linear_solver):
        return options.for_snes()
    return options


def solve_nonlinear_problem(
    residual_form,
    solution,
    *,
    bcs=None,
    jacobian_form=None,
    options: NonlinearSolverOptions | NewtonSolverOptions | None = None,
    petsc_options_prefix: str = "agentfem_nonlinear_",
) -> tuple[object, NonlinearSolveInfo | SerialNewtonInfo]:
    """Solve R(u; v) = 0. Only a converged solve may change the live field."""

    return _solve_variational(residual_form, solution, bcs=bcs, jacobian_form=jacobian_form,
                              options=options, petsc_options_prefix=petsc_options_prefix, plan=None)


@contextmanager
def _variational_sequence(options):
    """Lend symbolic analysis to one trajectory. Always reassemble and refactor values."""
    from .backends._cudss import uses_cuda

    if not isinstance(options, NewtonSolverOptions) or not uses_cuda(options.linear_solver):
        yield None, None
        return

    from functools import partial
    from .backends._newton import correction_plan

    with correction_plan(options) as plan:
        yield partial(_solve_variational, plan=plan), plan.close


def _solve_variational(residual_form, solution, *, bcs, jacobian_form, options,
                       petsc_options_prefix, plan, bindings=None):
    from dolfinx import has_petsc

    options = _variational_options(options)
    original = solution.x.array.copy()
    accepted = False
    try:
        if has_petsc and not isinstance(options, NewtonSolverOptions):
            solved, info = _solve_snes(
                residual_form, solution, bcs, jacobian_form, options, petsc_options_prefix,
                bindings=bindings)
        else:
            if bindings is not None:
                bindings.clear()
            from .backends._newton import solve_serial
            solved, info = solve_serial(residual_form, solution, bcs, jacobian_form, options,
                                        shared_plan=plan)
        accepted = info.converged
        return solved, info
    finally:
        if not accepted:
            if bindings is not None:
                bindings.clear()
            solution.x.array[:] = original
            solution.x.scatter_forward()


def _variational_workspace():
    """Offer reusable bindings only on backends that can safely own them."""
    from dolfinx import has_petsc

    return _SNESBindings() if has_petsc else None


class _SNESBindings:
    """One serial history's live forms, callbacks and SNES workspace, never its values."""

    def __init__(self):
        self.setups = self.reuses = 0
        self.clear()

    def clear(self):
        # NonlinearProblem owns and destroys its PETSc objects.
        self._problem = self._objects = self._configuration = None

    def summary(self):
        return {"snes_setups": self.setups, "snes_binding_reuses": self.reuses}

    def __call__(self, *args, **kwargs):
        return _solve_variational(*args, **kwargs, plan=None, bindings=self)

    @staticmethod
    def _configuration_for(residual, solution, jacobian, options, prefix):
        import ufl
        from dolfinx.mesh import MeshTags
        from petsc4py import PETSc

        # Other methods may intentionally carry iteration or preconditioner
        # state. Leave them (and external PETSc options) on the one-shot path.
        if (not isinstance(residual, ufl.Form) or jacobian is not None
                or solution.function_space.mesh.comm.size != 1
                or type(options) is not NonlinearSolverOptions
                or options.snes_type != "newtonls" or options.line_search_type not in ("bt", "basic")
                or options.ksp_type != "preonly" or options.pc_type != "lu"
                or options.factor_solver_type is not None or not prefix):
            return None
        # DOLFINx writes (and on some versions leaves) this policy under
        # the prefix. A fresh solve overwrites these exact keys as well.
        if PETSc.Options(prefix).getAll().keys() - options.petsc_options().keys():
            return None
        # Coefficient values and BC data are read during assembly. In contrast,
        # DOLFINx resolves integration entities when the form is bound.
        domains = []
        for integral in residual.integrals():
            metadata = integral.metadata()
            if any(type(v) not in (int, float, str, bool) for v in metadata.values()):
                return None
            tags = integral.subdomain_data()
            if tags is not None:
                if not isinstance(tags, MeshTags):
                    return None
                tags = (tags.indices.tobytes(), tags.values.tobytes())
            domains.append((tuple(metadata.items()), tags))
        return options, prefix, domains

    def bind(self, residual, solution, bcs, jacobian, options, prefix):
        configuration = self._configuration_for(residual, solution, jacobian, options, prefix)
        objects = (residual, solution, *bcs)
        if (configuration is not None and configuration == self._configuration
                and len(objects) == len(self._objects)
                and all(a is b for a, b in zip(objects, self._objects))):
            self.reuses += 1
            return self._problem
        self.clear()
        problem = _build_snes(residual, solution, bcs, jacobian, options, prefix)
        self.setups += 1
        if configuration is not None:
            self._problem, self._objects, self._configuration = problem, objects, configuration
        return problem


def _build_snes(residual_form, solution, bcs, jacobian_form, options, petsc_options_prefix):
    from dolfinx.fem.petsc import NonlinearProblem

    import ufl
    from .assembly import _shared_exterior_domains

    # NonlinearProblem compiles the UFL forms directly, bypassing make_form.
    # Distinct named boundaries can use identical local tag numbers.
    if isinstance(residual_form, ufl.Form):
        residual_form = _shared_exterior_domains(residual_form)
    if isinstance(jacobian_form, ufl.Form):
        jacobian_form = _shared_exterior_domains(jacobian_form)
    return NonlinearProblem(
        residual_form,
        solution,
        bcs=bcs,
        J=jacobian_form,
        petsc_options_prefix=petsc_options_prefix,
        petsc_options=options.petsc_options(),
    )


def _solve_snes(residual_form, solution, bcs, jacobian_form, options, petsc_options_prefix,
                *, bindings=None):
    build = _build_snes if bindings is None else bindings.bind
    problem = build(residual_form, solution, [] if bcs is None else list(bcs), jacobian_form,
                    options or NonlinearSolverOptions(), petsc_options_prefix)
    # DOLFINx copies the current trial field into x on every solve; its SNES
    # callbacks zero and reassemble F and J at the current iterate.
    solved = problem.solve()
    solved.x.scatter_forward()
    solver = problem.solver
    info = NonlinearSolveInfo(
        converged_reason=int(solver.getConvergedReason()),
        iterations=int(solver.getIterationNumber()),
        function_norm=float(solver.getFunctionNorm()),
    )
    return solved, info


def _prepare_hybrid_nonlinear_problem(
    residual_form,
    solution,
    contributions,
    *,
    bcs=None,
    jacobian_form=None,
    preconditioner_form=None,
    options=None,
    petsc_options_prefix: str = "agentfem_hybrid_nonlinear_",
):
    """Build the internal local-plus-nonlocal Newton promotion runtime."""

    from agentfem._hybrid_nonlinear import PreparedHybridNonlinearProblem

    selected = options or NonlinearSolverOptions(
        ksp_type="gmres",
        pc_type="lu",
    )
    if isinstance(selected, NewtonSolverOptions):
        selected = selected.for_snes()

    return PreparedHybridNonlinearProblem(
        residual_form,
        solution,
        contributions,
        bcs=bcs,
        jacobian_form=jacobian_form,
        preconditioner_form=preconditioner_form,
        options=selected,
        solve_info_factory=NonlinearSolveInfo,
        petsc_options_prefix=petsc_options_prefix,
    )


def _validate_affine_state_transaction(transaction) -> None:
    if transaction is None:
        return
    required = (
        "refresh_trial",
        "commit_increment",
        "rollback_increment",
        "snapshot_accepted_boundary",
        "restore_accepted_boundary",
    )
    missing = [
        name for name in required if not callable(getattr(transaction, name, None))
    ]
    if missing:
        raise TypeError(
            "Affine state_transaction must provide callable "
            + ", ".join(f"{name}()" for name in required)
            + f"; missing {', '.join(missing)}."
        )


def _refresh_affine_trial_state(
    transaction,
    *,
    start_factor: float,
    target_factor: float,
):
    if transaction is None:
        return None
    return transaction.refresh_trial(
        start_factor=float(start_factor),
        target_factor=float(target_factor),
    )


def _try_refresh_affine_trial_state(
    transaction,
    *,
    start_factor: float,
    target_factor: float,
) -> tuple[bool, str]:
    """Refresh one constitutive trial without bypassing cutback semantics."""

    if transaction is None:
        return True, ""
    try:
        _refresh_affine_trial_state(
            transaction,
            start_factor=start_factor,
            target_factor=target_factor,
        )
    except Exception as exc:
        return (
            False,
            f"constitutive update failed: {type(exc).__name__}: {exc}",
        )
    return True, ""


def _commit_affine_trial_state(
    transaction,
    *,
    start_factor: float,
    target_factor: float,
) -> None:
    if transaction is None:
        return
    transaction.commit_increment(
        start_factor=float(start_factor),
        target_factor=float(target_factor),
    )


def _rollback_affine_trial_state(
    transaction,
    *,
    accepted_factor: float,
) -> None:
    if transaction is None:
        return
    transaction.rollback_increment(accepted_factor=float(accepted_factor))


def _snapshot_affine_accepted_state(transaction):
    """Capture the last committed boundary before a provisional commit."""

    if transaction is None:
        return None
    return transaction.snapshot_accepted_boundary()


def _restore_affine_accepted_state(transaction, snapshot) -> None:
    """Restore a committed boundary after a failed trial or commit."""

    if transaction is None:
        return
    transaction.restore_accepted_boundary(snapshot)


def _restore_affine_increment(
    *,
    function,
    nodal_state,
    transaction,
    transaction_state,
    accepted_history,
    accepted_history_state,
    attempted_history,
    attempted_history_state,
    on_acceptance_failure,
) -> None:
    """Restore the accepted boundary preceding an interrupted increment."""

    function.x.array[:] = nodal_state
    function.x.scatter_forward()
    _restore_affine_accepted_state(transaction, transaction_state)
    accepted_history[:] = accepted_history_state
    attempted_history[:] = attempted_history_state
    if on_acceptance_failure is not None:
        on_acceptance_failure()


def _run_affine_acceptance_stage(
    function,
    *,
    stage: str,
    callback,
    args=(),
    kwargs=None,
) -> None:
    """Run one post-convergence stage with rank-consistent failure semantics.

    Accepted-boundary callbacks may write output, update histories, or create a
    checkpoint.  A filesystem or observer failure can therefore occur on only
    one MPI rank.  Letting the remaining ranks continue would split the
    accepted lifecycle and can deadlock the next constitutive collective.  The
    callback itself is executed on every rank, then its outcome is gathered
    before any later acceptance stage begins.

    Callback implementations must keep their own internal collective ordering
    deterministic.  This guard covers the common and otherwise dangerous case
    in which a local operation fails after the shared snapshot/assembly work.
    """

    comm = function.function_space.mesh.comm
    local_error = None
    try:
        callback(*args, **({} if kwargs is None else kwargs))
    except BaseException as exc:
        if comm.size == 1:
            raise
        local_error = f"{type(exc).__name__}: {exc}"
    errors = comm.allgather(local_error)
    if any(error is not None for error in errors):
        rank = next(index for index, error in enumerate(errors) if error is not None)
        raise RuntimeError(
            f"Rank {rank}: affine accepted-boundary {stage} failed: {errors[rank]}"
        )


def solve_affine_nonlinear_path(
    residual_form,
    jacobian_form,
    solution,
    constraint,
    *,
    load_factors=None,
    incrementation=None,
    output_factors=(),
    options: AffineNewtonOptions | NewtonSolverOptions | None = None,
    on_increment=None,
    on_accepted_boundary=None,
    on_acceptance_failure=None,
    on_trial_start=None,
    equilibrium_procedure=None,
    acceptance_check=None,
    inelastic_increment_measure: str | None = None,
    state_transaction=None,
    full_space_operators=(),
    stop_factor: float = 1.0,
    accepted_history=(),
    attempted_history=(),
    next_increment_size: float | None = None,
    reporter=None,
    step_name: str = "affine_nonlinear",
    step_number: int = 1,
) -> tuple[object, AffineLoadPathInfo]:
    """Solve a nonlinear path under ``u = T q + u_bar`` constraints.

    The implementation assembles the ordinary full-space DOLFINx residual and
    tangent, then applies exact variational reduction.  This keeps constitutive
    forms independent of the constraint backend.  A stateful constitutive
    provider may supply ``state_transaction`` with ``refresh_trial()``,
    ``commit_increment()`` and ``rollback_increment()`` methods. Trial fields
    are refreshed after every reconstructed displacement, including line-search
    probes, before residual or tangent assembly.
    """

    selected = options or AffineNewtonOptions()
    if isinstance(selected, NewtonSolverOptions):
        selected = selected.for_affine_reduction()
    if selected.preconditioner_reuse != "none":
        function = solution.value if hasattr(solution, "value") else solution
        if function.function_space.mesh.comm.size != 1:
            raise NotImplementedError(
                "AFM-LINEAR-REUSE-MPI: adaptive preconditioning is validated "
                "only for serial affine Newton."
            )
    _validate_affine_state_transaction(state_transaction)
    operators = tuple(full_space_operators)
    if equilibrium_procedure is not None and not callable(
        getattr(equilibrium_procedure, "solve", None)
    ):
        raise TypeError("An affine equilibrium Procedure requires solve().")
    if any(
        not all(callable(getattr(item, name, None)) for name in (
            "evaluate", "add_residual", "add_tangent",
        ))
        for item in operators
    ):
        raise TypeError(
            "Affine full-space Operators require evaluate/add_residual/add_tangent."
        )
    control = step_controls.normalize(
        incrementation,
        load_factors=load_factors,
        inelastic_feedback=(
            callable(acceptance_check)
            and isinstance(inelastic_increment_measure, str)
            and bool(inelastic_increment_measure.strip())
            and (solution.value if hasattr(solution, "value") else solution).function_space.mesh.comm.size == 1
        ),
    )
    selected_stop = float(stop_factor)
    if not np.isfinite(selected_stop) or not 0.0 < selected_stop <= 1.0:
        raise ValueError("Affine stop_factor must be finite and in (0, 1].")
    history = list(accepted_history)
    attempt_history = list(attempted_history)
    accepted_factor = (
        float(history[-1].load_factor)
        if history
        else float(getattr(state_transaction, "accepted_factor", 0.0))
    )
    if accepted_factor >= selected_stop - 1.0e-12:
        raise ValueError(
            "Affine stop_factor must exceed the currently accepted load factor."
        )
    _set_affine_operator_factor(operators, accepted_factor)
    if history and any(not item.converged for item in history):
        raise ValueError("Affine accepted_history contains a rejected increment.")
    if isinstance(control, step_controls.FixedIncrementation):
        _validate_fixed_affine_resume(control, accepted_factor, selected_stop)
    constraint_factors = (
        tuple(constraint.required_load_factors())
        if hasattr(constraint, "required_load_factors")
        else ()
    )
    required_factors = _normalized_output_factors(
        tuple(sorted(set((*tuple(output_factors), *constraint_factors))))
    )
    if isinstance(control, step_controls.FixedIncrementation):
        missing_path_factors = tuple(
            factor
            for factor in constraint_factors
            if not any(
                abs(float(factor) - float(declared)) <= 1.0e-12
                for declared in control.load_factors
            )
        )
        if missing_path_factors:
            raise ValueError(
                "Fixed affine incrementation must include every physical "
                "deformation-path knot; missing "
                f"{missing_path_factors}."
            )

    residual = fem.form(residual_form)
    jacobian = fem.form(jacobian_form)
    function = solution.value if hasattr(solution, "value") else solution
    space = function.function_space
    block_size = int(space.dofmap.index_map_bs)
    coordinates = (
        None
        if hasattr(constraint, "initial_reduced_values")
        else np.asarray(space.tabulate_dof_coordinates(), dtype=float)
    )
    if space.mesh.comm.size > 1:
        if equilibrium_procedure is not None:
            raise NotImplementedError(
                "Custom affine equilibrium Procedures are serial-only."
            )
        if operators:
            raise NotImplementedError(
                "AFM-IMPLICIT-CONTACT-MPI: external affine Operators require "
                "distributed owner/ghost residual and tangent assembly."
            )
        return _solve_distributed_affine_nonlinear_path(
            residual,
            jacobian,
            function,
            constraint,
            control=control,
            required_factors=required_factors,
            options=selected,
            on_increment=on_increment,
            on_accepted_boundary=on_accepted_boundary,
            on_acceptance_failure=on_acceptance_failure,
            acceptance_check=acceptance_check,
            state_transaction=state_transaction,
            stop_factor=selected_stop,
            accepted_history=history,
            attempted_history=attempt_history,
            next_increment_size=next_increment_size,
            reporter=reporter,
            step_name=step_name,
            step_number=step_number,
        )
    previous_reduced: np.ndarray | None = None
    previous_affine: np.ndarray | None = None
    total_attempts = len(attempt_history)
    cutbacks = 0
    proposed_size = (
        (control.initial if next_increment_size is None else float(next_increment_size))
        if isinstance(control, step_controls.AutomaticIncrementation)
        else _next_fixed_affine_factor(control, accepted_factor)
    )
    if accepted_factor > 1.0e-12:
        start_reduction = constraint.reduction(accepted_factor)
        start_F = constraint.deformation_gradient_at(accepted_factor)
        previous_affine = constraint.initial_reduced_values(
            start_reduction,
            start_F,
        )
        previous_reduced = function.x.array[
            start_reduction.independent_full_dofs
        ].copy()
        reconstructed = start_reduction.reconstruct(previous_reduced)
        if reconstructed.shape != function.x.array.shape or not np.allclose(
            reconstructed,
            function.x.array,
            rtol=0.0,
            atol=max(1.0e-11, 10.0 * float(getattr(constraint, "tolerance", 1.0e-12))),
        ):
            raise ValueError(
                "Restored affine displacement does not satisfy the checkpointed "
                "constraint and prescribed-control state."
            )
    _emit(
        reporter,
        SolveEvent(
            "step_resumed" if accepted_factor > 1.0e-12 else "step_started",
            step_name,
            step_number=step_number,
            incrementation=control.summary()["kind"],
        ),
    )

    while accepted_factor < selected_stop - 1.0e-12:
        increment_started = time.perf_counter()
        increment_number = len(history) + 1
        if isinstance(control, step_controls.AutomaticIncrementation):
            if len(history) >= control.max_increments:
                message = (
                    f"maximum accepted increments ({control.max_increments}) "
                    "reached before load factor 1.0"
                )
                return _failed_affine_path(
                    function,
                    history,
                    attempt_history,
                    control,
                    selected,
                    reporter,
                    step_name,
                    step_number,
                    increment_number,
                    total_attempts,
                    accepted_factor,
                    message,
                )
            factor = min(selected_stop, accepted_factor + proposed_size)
            next_output = _next_output_factor(required_factors, accepted_factor)
            if next_output is not None:
                factor = min(factor, next_output)
        else:
            factor = _next_fixed_affine_factor(control, accepted_factor)
        attempt_number = cutbacks + 1
        total_attempts += 1
        _emit(
            reporter,
            SolveEvent(
                "increment_started",
                step_name,
                step_number=step_number,
                increment=increment_number,
                attempt=attempt_number,
                start_factor=accepted_factor,
                target_factor=factor,
            ),
        )
        if on_trial_start is not None:
            on_trial_start()
        rollback = function.x.array.copy()
        accepted_transaction_state = _snapshot_affine_accepted_state(state_transaction)
        accepted_history_state = list(history)
        attempted_history_state = list(attempt_history)
        # One rollback boundary covers reconstruction, equilibrium, acceptance
        # checks and publication. Only the frozen solve needs the PETSc matrix.
        trial_start = accepted_factor
        try:
            _set_affine_operator_factor(operators, factor)
            reduction = constraint.reduction(factor)
            current_F = constraint.deformation_gradient_at(factor)
            if hasattr(constraint, "initial_reduced_values"):
                current_affine = constraint.initial_reduced_values(
                    reduction,
                    current_F,
                )
            else:
                current_affine = reduction.initial_reduced_values(
                    coordinates,
                    current_F,
                    block_size=block_size,
                )
            if previous_reduced is None:
                reduced_values = current_affine.copy()
            else:
                if previous_reduced.size != reduction.reduced_size:
                    raise RuntimeError(
                        "Affine reduction topology changed between load increments."
                    )
                reduced_values = previous_reduced + current_affine - previous_affine
            _assign_reconstructed(function, reduction, reduced_values)
            T = reduction.matrix(function.function_space.mesh.comm)
            try:
                solve_equilibrium = (
                    solve_serial_affine_equilibrium if equilibrium_procedure is None
                    else equilibrium_procedure.solve
                )
                equilibrium = solve_equilibrium(
                    residual, jacobian, function, reduction, T, reduced_values,
                    options=selected, operators=operators,
                    transaction=state_transaction, start_factor=accepted_factor,
                    target_factor=factor, reporter=reporter, step_name=step_name,
                    step_number=step_number, increment_number=increment_number,
                    attempt_number=attempt_number,
                )
            except BaseException as original:
                try:
                    T.destroy()
                except Exception as cleanup:
                    original.add_note(f"Failed to release affine transformation: {cleanup}")
                raise
            else:
                T.destroy()
            reduced_values = equilibrium.reduced_values
            initial_norm = equilibrium.initial_norm
            current_norm = equilibrium.residual_norm
            threshold = equilibrium.threshold
            converged = equilibrium.converged
            iteration = equilibrium.iterations
            accepted_steps = equilibrium.step_lengths
            linear_solve_iterations = equilibrium.linear_iterations
            linear_solve_reasons = equilibrium.linear_reasons
            constitutive_message = equilibrium.message

            checks = dict(equilibrium.procedure_checks)
            acceptance_message = constitutive_message
            if converged and acceptance_check is not None:
                checks.update(acceptance_check())
                if not bool(checks.get("accepted", True)):
                    converged = False
                    acceptance_message = str(
                        checks.get(
                            "message",
                            "increment failed its physical acceptance check",
                        )
                    )
            mismatch = float(constraint.mismatch(factor))
            increment_info = AffineLoadIncrementInfo(
                load_factor=factor,
                converged=converged,
                iterations=iteration,
                initial_residual_norm=initial_norm,
                residual_norm=current_norm,
                accepted_step_lengths=tuple(accepted_steps),
                reduced_dofs=reduction.reduced_size,
                equation_mismatch=mismatch,
                increment=increment_number,
                attempt=attempt_number,
                start_load_factor=accepted_factor,
                message=acceptance_message,
                checks=checks,
                total_seconds=float(
                    function.function_space.mesh.comm.allreduce(
                        time.perf_counter() - increment_started,
                        op=MPI.MAX,
                    )
                ),
                linear_solve_calls=len(linear_solve_reasons),
                linear_iterations=sum(linear_solve_iterations),
                linear_converged_reasons=tuple(linear_solve_reasons),
            )
            attempt_history.append(increment_info)
            if converged:
                _commit_affine_trial_state(
                    state_transaction,
                    start_factor=accepted_factor,
                    target_factor=factor,
                )
                previous_reduced = reduced_values.copy()
                previous_affine = current_affine.copy()
                history.append(increment_info)
                accepted_size = factor - accepted_factor
                accepted_factor = factor
                cutbacks = 0
                if isinstance(control, step_controls.AutomaticIncrementation):
                    proposed_size = step_controls._after_convergence(
                        control,
                        accepted_size,
                        (iteration if equilibrium.adaptation_iterations is None
                         else equilibrium.adaptation_iterations),
                        inelastic_increment=checks.get(inelastic_increment_measure),
                    )
                if on_increment is not None:
                    _run_affine_acceptance_stage(
                        function,
                        stage="output/observer callback",
                        callback=on_increment,
                        args=(len(history), factor, function, increment_info),
                    )
                converged_event = SolveEvent(
                    "increment_converged",
                    step_name,
                    step_number=step_number,
                    increment=increment_number,
                    attempt=attempt_number,
                    start_factor=increment_info.start_load_factor,
                    target_factor=factor,
                    iteration=iteration,
                    residual_norm=current_norm,
                    metrics={
                        "total_seconds": increment_info.total_seconds,
                        "linear_solve_calls": float(increment_info.linear_solve_calls),
                        "linear_iterations": float(increment_info.linear_iterations),
                    },
                )
                _run_affine_acceptance_stage(
                    function,
                    stage="progress callback",
                    callback=_emit,
                    args=(reporter, converged_event),
                )
                if on_accepted_boundary is not None:
                    _run_affine_acceptance_stage(
                        function,
                        stage="lifecycle/checkpoint callback",
                        callback=_notify_affine_accepted_boundary,
                        args=(
                            on_accepted_boundary,
                            function,
                            history,
                            attempt_history,
                            control,
                            proposed_size,
                            factor,
                        ),
                    )
                continue
        except BaseException as original:
            try:
                _restore_affine_increment(
                    function=function,
                    nodal_state=rollback,
                    transaction=state_transaction,
                    transaction_state=accepted_transaction_state,
                    accepted_history=history,
                    accepted_history_state=accepted_history_state,
                    attempted_history=attempt_history,
                    attempted_history_state=attempted_history_state,
                    on_acceptance_failure=on_acceptance_failure,
                )
                _set_affine_operator_factor(operators, trial_start)
            except Exception as cleanup:
                original.add_note(f"Failed to restore accepted affine state: {cleanup}")
            raise

        function.x.array[:] = rollback
        function.x.scatter_forward()
        _set_affine_operator_factor(operators, accepted_factor)
        _rollback_affine_trial_state(
            state_transaction,
            accepted_factor=accepted_factor,
        )
        if on_acceptance_failure is not None:
            on_acceptance_failure()
        if isinstance(control, step_controls.FixedIncrementation):
            message = (
                f"fixed increment failed at load factor {factor:.6g}: "
                f"residual={_residual_text(current_norm)}, "
                f"threshold={threshold:.6e}"
                + ("; " + acceptance_message if acceptance_message else "")
            )
            return _failed_affine_path(
                function,
                history,
                attempt_history,
                control,
                selected,
                reporter,
                step_name,
                step_number,
                increment_number,
                total_attempts,
                factor,
                message,
                iteration=iteration,
                residual_norm=current_norm,
            )

        cutbacks += 1
        next_size = control.after_failure(factor - accepted_factor)
        if cutbacks > control.max_cutbacks or next_size < control.minimum - 1.0e-15:
            reason = (
                f"maximum cutbacks ({control.max_cutbacks}) exceeded"
                if cutbacks > control.max_cutbacks
                else f"required increment {next_size:.3g} is below minimum {control.minimum:.3g}"
            )
            message = (
                f"automatic increment failed near load factor {factor:.6g}: {reason}"
            )
            return _failed_affine_path(
                function,
                history,
                attempt_history,
                control,
                selected,
                reporter,
                step_name,
                step_number,
                increment_number,
                total_attempts,
                factor,
                message,
                iteration=iteration,
                residual_norm=current_norm,
            )
        proposed_size = max(control.minimum, next_size)
        _emit(
            reporter,
            SolveEvent(
                "increment_cutback",
                step_name,
                step_number=step_number,
                increment=increment_number,
                attempt=attempt_number,
                start_factor=accepted_factor,
                target_factor=factor,
                iteration=iteration,
                residual_norm=current_norm,
                next_increment=proposed_size,
                message=acceptance_message,
            ),
        )

    function.x.scatter_forward()
    _emit(
        reporter,
        SolveEvent(
            "step_completed" if selected_stop >= 1.0 - 1.0e-12 else "step_paused",
            step_name,
            step_number=step_number,
            increment=len(history),
            attempt=total_attempts,
            target_factor=selected_stop,
        ),
    )
    return function, AffineLoadPathInfo(
        tuple(history),
        tuple(attempt_history),
        control,
        selected_stop,
        (
            proposed_size
            if isinstance(control, step_controls.AutomaticIncrementation)
            and selected_stop < 1.0 - 1.0e-12
            else None
        ),
    )


def _notify_affine_accepted_boundary(
    callback,
    function,
    accepted_history,
    attempted_history,
    control,
    proposed_size,
    accepted_factor,
) -> None:
    """Publish one fully committed boundary to the owning lifecycle.

    Checkpoint writers need the complete accepted and attempted path after the
    constitutive transaction has committed.  Keeping this callback distinct
    from spatial output avoids making checkpoint cadence depend on field-output
    cadence.
    """

    if callback is None:
        return
    next_size = (
        float(proposed_size)
        if isinstance(control, step_controls.AutomaticIncrementation)
        and float(accepted_factor) < 1.0 - 1.0e-12
        else None
    )
    callback(
        function,
        tuple(accepted_history),
        tuple(attempted_history),
        next_size,
    )


def _solve_distributed_affine_nonlinear_path(
    residual,
    jacobian,
    function,
    constraint,
    *,
    control,
    required_factors,
    options,
    on_increment,
    on_accepted_boundary,
    on_acceptance_failure,
    acceptance_check,
    state_transaction,
    stop_factor,
    accepted_history,
    attempted_history,
    next_increment_size,
    reporter,
    step_name,
    step_number,
):
    """Distributed Newton path using homogeneous ``dolfinx_mpc`` corrections."""

    reduction = constraint.distributed_reduction()
    dolfinx_mpc = None
    if reduction.transformation is None:
        import dolfinx_mpc as _dolfinx_mpc

        dolfinx_mpc = _dolfinx_mpc
    correction = (
        None if reduction.transformation is not None else reduction.correction()
    )
    if correction is not None:
        reduction.validate_prefix_layout(correction)
    history = list(accepted_history)
    attempt_history = list(attempted_history)
    accepted_factor = (
        float(history[-1].load_factor)
        if history
        else float(getattr(state_transaction, "accepted_factor", 0.0))
    )
    total_attempts = len(attempt_history)
    cutbacks = 0
    proposed_size = (
        (control.initial if next_increment_size is None else float(next_increment_size))
        if isinstance(control, step_controls.AutomaticIncrementation)
        else _next_fixed_affine_factor(control, accepted_factor)
    )
    if accepted_factor <= 1.0e-12:
        function.x.array[:] = 0.0
        function.x.scatter_forward()
    elif float(constraint.mismatch(accepted_factor)) > max(
        1.0e-10,
        10.0 * float(getattr(constraint, "tolerance", 1.0e-12)),
    ):
        raise ValueError(
            "Restored distributed affine displacement violates its equation state."
        )
    _emit(
        reporter,
        SolveEvent(
            "step_resumed" if accepted_factor > 1.0e-12 else "step_started",
            step_name,
            step_number=step_number,
            incrementation=control.summary()["kind"],
            message="distributed affine solve with dolfinx_mpc",
        ),
    )

    while accepted_factor < stop_factor - 1.0e-12:
        increment_started = time.perf_counter()
        increment_number = len(history) + 1
        if isinstance(control, step_controls.AutomaticIncrementation):
            if len(history) >= control.max_increments:
                message = (
                    f"maximum accepted increments ({control.max_increments}) "
                    "reached before load factor 1.0"
                )
                return _failed_affine_path(
                    function,
                    history,
                    attempt_history,
                    control,
                    options,
                    reporter,
                    step_name,
                    step_number,
                    increment_number,
                    total_attempts,
                    accepted_factor,
                    message,
                )
            factor = min(stop_factor, accepted_factor + proposed_size)
            next_output = _next_output_factor(required_factors, accepted_factor)
            if next_output is not None:
                factor = min(factor, next_output)
        else:
            factor = _next_fixed_affine_factor(control, accepted_factor)

        attempt_number = cutbacks + 1
        total_attempts += 1
        _emit(
            reporter,
            SolveEvent(
                "increment_started",
                step_name,
                step_number=step_number,
                increment=increment_number,
                attempt=attempt_number,
                start_factor=accepted_factor,
                target_factor=factor,
            ),
        )
        rollback = function.x.array.copy()
        accepted_transaction_state = _snapshot_affine_accepted_state(state_transaction)
        accepted_history_state = list(history)
        attempted_history_state = list(attempt_history)
        constraint.apply_affine_increment(accepted_factor, factor)
        trial_valid, constitutive_message = _try_refresh_affine_trial_state(
            state_transaction,
            start_factor=accepted_factor,
            target_factor=factor,
        )

        accepted_steps: list[float] = []
        linear_solve_iterations: list[int] = []
        linear_solve_reasons: list[int] = []
        initial_norm = (
            _distributed_reduced_residual_norm(
                residual,
                reduction,
                dolfinx_mpc,
            )
            if trial_valid
            else float("inf")
        )
        current_norm = initial_norm
        threshold = (
            options.atol + options.rtol * initial_norm
            if np.isfinite(initial_norm)
            else options.atol
        )
        converged = np.isfinite(current_norm) and current_norm <= threshold
        iteration = 0
        while not converged and iteration < options.max_it:
            if not np.isfinite(current_norm):
                break
            iteration += 1
            direction, linear_info = _distributed_newton_direction(
                residual,
                jacobian,
                correction,
                reduction,
                dolfinx_mpc,
                options,
            )
            linear_solve_iterations.append(int(linear_info.iterations))
            linear_solve_reasons.append(int(linear_info.converged_reason))
            if direction is None:
                _emit(
                    reporter,
                    SolveEvent(
                        "iteration",
                        step_name,
                        step_number=step_number,
                        increment=increment_number,
                        attempt=attempt_number,
                        start_factor=accepted_factor,
                        target_factor=factor,
                        iteration=iteration,
                        residual_norm=current_norm,
                        step_length=0.0,
                        message=(
                            "linear correction failed: "
                            f"KSP reason {linear_info.converged_reason}"
                        ),
                    ),
                )
                break
            base = function.x.array.copy()
            alpha = 1.0
            accepted = False
            trial_failure_message = ""
            while alpha + 1.0e-15 >= options.line_search_minimum:
                function.x.array[:] = base + alpha * direction
                function.x.scatter_forward()
                trial_valid, trial_message = _try_refresh_affine_trial_state(
                    state_transaction,
                    start_factor=accepted_factor,
                    target_factor=factor,
                )
                if trial_valid:
                    trial_norm = _distributed_reduced_residual_norm(
                        residual,
                        reduction,
                        dolfinx_mpc,
                    )
                else:
                    trial_norm = float("inf")
                    trial_failure_message = trial_message
                if np.isfinite(trial_norm) and (
                    options.line_search == "basic"
                    or trial_norm <= options.atol
                    or trial_norm <= current_norm * (1.0 - 1.0e-4 * alpha)
                ):
                    current_norm = trial_norm
                    accepted_steps.append(alpha)
                    accepted = True
                    break
                if options.line_search == "basic":
                    break
                alpha *= options.line_search_reduction
            if not accepted:
                function.x.array[:] = base
                function.x.scatter_forward()
                restored, restore_message = _try_refresh_affine_trial_state(
                    state_transaction,
                    start_factor=accepted_factor,
                    target_factor=factor,
                )
                if not restored:
                    trial_failure_message = restore_message
                if trial_failure_message:
                    constitutive_message = trial_failure_message
                _emit(
                    reporter,
                    SolveEvent(
                        "iteration",
                        step_name,
                        step_number=step_number,
                        increment=increment_number,
                        attempt=attempt_number,
                        start_factor=accepted_factor,
                        target_factor=factor,
                        iteration=iteration,
                        residual_norm=current_norm,
                        step_length=0.0,
                        message=trial_failure_message,
                    ),
                )
                break
            _emit(
                reporter,
                SolveEvent(
                    "iteration",
                    step_name,
                    step_number=step_number,
                    increment=increment_number,
                    attempt=attempt_number,
                    start_factor=accepted_factor,
                    target_factor=factor,
                    iteration=iteration,
                    residual_norm=current_norm,
                    step_length=accepted_steps[-1],
                ),
            )
            converged = current_norm <= threshold

        checks = {}
        acceptance_message = constitutive_message
        if converged and acceptance_check is not None:
            checks = dict(acceptance_check())
            if not bool(checks.get("accepted", True)):
                converged = False
                acceptance_message = str(
                    checks.get(
                        "message",
                        "increment failed its physical acceptance check",
                    )
                )
        mismatch = float(constraint.mismatch(factor))
        increment_info = AffineLoadIncrementInfo(
            load_factor=factor,
            converged=converged,
            iterations=iteration,
            initial_residual_norm=initial_norm,
            residual_norm=current_norm,
            accepted_step_lengths=tuple(accepted_steps),
            reduced_dofs=reduction.reduced_size,
            equation_mismatch=mismatch,
            increment=increment_number,
            attempt=attempt_number,
            start_load_factor=accepted_factor,
            message=acceptance_message,
            checks=checks,
            total_seconds=float(
                function.function_space.mesh.comm.allreduce(
                    time.perf_counter() - increment_started,
                    op=MPI.MAX,
                )
            ),
            linear_solve_calls=len(linear_solve_reasons),
            linear_iterations=sum(linear_solve_iterations),
            linear_converged_reasons=tuple(linear_solve_reasons),
        )
        attempt_history.append(increment_info)
        if converged:
            try:
                _commit_affine_trial_state(
                    state_transaction,
                    start_factor=accepted_factor,
                    target_factor=factor,
                )
                history.append(increment_info)
                accepted_size = factor - accepted_factor
                accepted_factor = factor
                cutbacks = 0
                if isinstance(control, step_controls.AutomaticIncrementation):
                    proposed_size = control.after_convergence(
                        accepted_size,
                        iteration,
                    )
                if on_increment is not None:
                    _run_affine_acceptance_stage(
                        function,
                        stage="output/observer callback",
                        callback=on_increment,
                        args=(len(history), factor, function, increment_info),
                    )
                converged_event = SolveEvent(
                    "increment_converged",
                    step_name,
                    step_number=step_number,
                    increment=increment_number,
                    attempt=attempt_number,
                    start_factor=increment_info.start_load_factor,
                    target_factor=factor,
                    iteration=iteration,
                    residual_norm=current_norm,
                    metrics={
                        "total_seconds": increment_info.total_seconds,
                        "linear_solve_calls": float(increment_info.linear_solve_calls),
                        "linear_iterations": float(increment_info.linear_iterations),
                    },
                )
                _run_affine_acceptance_stage(
                    function,
                    stage="progress callback",
                    callback=_emit,
                    args=(reporter, converged_event),
                )
                if on_accepted_boundary is not None:
                    _run_affine_acceptance_stage(
                        function,
                        stage="lifecycle/checkpoint callback",
                        callback=_notify_affine_accepted_boundary,
                        args=(
                            on_accepted_boundary,
                            function,
                            history,
                            attempt_history,
                            control,
                            proposed_size,
                            factor,
                        ),
                    )
            except BaseException:
                _restore_affine_increment(
                    function=function,
                    nodal_state=rollback,
                    transaction=state_transaction,
                    transaction_state=accepted_transaction_state,
                    accepted_history=history,
                    accepted_history_state=accepted_history_state,
                    attempted_history=attempt_history,
                    attempted_history_state=attempted_history_state,
                    on_acceptance_failure=on_acceptance_failure,
                )
                raise
            continue

        function.x.array[:] = rollback
        function.x.scatter_forward()
        _rollback_affine_trial_state(
            state_transaction,
            accepted_factor=accepted_factor,
        )
        if isinstance(control, step_controls.FixedIncrementation):
            message = (
                f"fixed increment failed at load factor {factor:.6g}: "
                f"residual={_residual_text(current_norm)}, "
                f"threshold={threshold:.6e}"
                + ("; " + acceptance_message if acceptance_message else "")
            )
            return _failed_affine_path(
                function,
                history,
                attempt_history,
                control,
                options,
                reporter,
                step_name,
                step_number,
                increment_number,
                total_attempts,
                factor,
                message,
                iteration=iteration,
                residual_norm=current_norm,
            )

        cutbacks += 1
        next_size = control.after_failure(factor - accepted_factor)
        if cutbacks > control.max_cutbacks or next_size < control.minimum - 1.0e-15:
            reason = (
                f"maximum cutbacks ({control.max_cutbacks}) exceeded"
                if cutbacks > control.max_cutbacks
                else f"required increment {next_size:.3g} is below minimum {control.minimum:.3g}"
            )
            message = (
                f"automatic increment failed near load factor {factor:.6g}: {reason}"
            )
            return _failed_affine_path(
                function,
                history,
                attempt_history,
                control,
                options,
                reporter,
                step_name,
                step_number,
                increment_number,
                total_attempts,
                factor,
                message,
                iteration=iteration,
                residual_norm=current_norm,
            )
        proposed_size = max(control.minimum, next_size)
        _emit(
            reporter,
            SolveEvent(
                "increment_cutback",
                step_name,
                step_number=step_number,
                increment=increment_number,
                attempt=attempt_number,
                start_factor=accepted_factor,
                target_factor=factor,
                iteration=iteration,
                residual_norm=current_norm,
                next_increment=proposed_size,
                message=acceptance_message,
            ),
        )

    function.x.scatter_forward()
    _emit(
        reporter,
        SolveEvent(
            "step_completed" if stop_factor >= 1.0 - 1.0e-12 else "step_paused",
            step_name,
            step_number=step_number,
            increment=len(history),
            attempt=total_attempts,
            target_factor=stop_factor,
        ),
    )
    return function, AffineLoadPathInfo(
        tuple(history),
        tuple(attempt_history),
        control,
        stop_factor,
        (
            proposed_size
            if isinstance(control, step_controls.AutomaticIncrementation)
            and stop_factor < 1.0 - 1.0e-12
            else None
        ),
    )


def _distributed_reduced_residual_norm(
    residual,
    reduction,
    dolfinx_mpc,
) -> float:
    from petsc4py import PETSc
    import dolfinx.fem.petsc as fem_petsc
    if reduction.transformation is not None:
        full_vector = fem_petsc.assemble_vector(residual)
        full_vector.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        reduced_vector = reduction.transformation.createVecRight()
        reduction.transformation.multTranspose(full_vector, reduced_vector)
        value = float(reduced_vector.norm())
        full_vector.destroy()
        reduced_vector.destroy()
        return value
    vector = dolfinx_mpc.assemble_vector(residual, reduction.mpc)
    vector.ghostUpdate(
        addv=PETSc.InsertMode.ADD,
        mode=PETSc.ScatterMode.REVERSE,
    )
    _homogenize_mpc_vector(vector, reduction.mpc)
    fem_petsc.set_bc(vector, reduction.bcs)
    value = float(vector.norm())
    vector.destroy()
    return value


def _distributed_newton_direction(
    residual,
    jacobian,
    correction,
    reduction,
    dolfinx_mpc,
    options,
) -> tuple[np.ndarray | None, LinearSolveInfo]:
    from petsc4py import PETSc
    import dolfinx.fem.petsc as fem_petsc
    if reduction.transformation is not None:
        full_residual = fem_petsc.assemble_vector(residual)
        full_residual.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        right_hand_side = reduction.transformation.createVecRight()
        reduction.transformation.multTranspose(full_residual, right_hand_side)
        right_hand_side.scale(-1.0)
        full_tangent = fem_petsc.assemble_matrix(jacobian)
        full_tangent.assemble()
        reduced_tangent = full_tangent.PtAP(reduction.transformation)
        reduced_correction = reduction.transformation.createVecRight()
        reduced_correction.set(0.0)
        info = solve_matrix_system(
            reduced_tangent,
            right_hand_side,
            reduced_correction,
            options.linear_options,
            raise_on_failure=False,
        )
        direction = None
        full_direction = None
        if info.converged:
            full_direction = reduction.transformation.createVecLeft()
            reduction.transformation.mult(reduced_correction, full_direction)
            full_function = fem.Function(
                reduction.original_space,
                name="AffineCorrection",
            )
            owned_size = int(
                reduction.original_space.dofmap.index_map.size_local
                * reduction.original_space.dofmap.index_map_bs
            )
            full_function.x.array[:owned_size] = np.asarray(
                full_direction.array_r,
                dtype=PETSc.ScalarType,
            )
            full_function.x.scatter_forward()
            direction = full_function.x.array.copy()
        full_residual.destroy()
        right_hand_side.destroy()
        full_tangent.destroy()
        reduced_tangent.destroy()
        reduced_correction.destroy()
        if full_direction is not None:
            full_direction.destroy()
        return direction, info
    full_residual = dolfinx_mpc.assemble_vector(residual, reduction.mpc)
    full_residual.ghostUpdate(
        addv=PETSc.InsertMode.ADD,
        mode=PETSc.ScatterMode.REVERSE,
    )
    _homogenize_mpc_vector(full_residual, reduction.mpc)
    fem_petsc.set_bc(full_residual, reduction.bcs)
    tangent = dolfinx_mpc.assemble_matrix(
        jacobian,
        reduction.mpc,
        bcs=reduction.bcs,
    )
    tangent.assemble()
    right_hand_side = full_residual.copy()
    right_hand_side.scale(-1.0)
    correction.x.array[:] = 0.0
    info = solve_matrix_system(
        tangent,
        right_hand_side,
        correction.x.petsc_vec,
        options.linear_options,
        raise_on_failure=False,
    )
    direction = None
    if info.converged:
        correction.x.scatter_forward()
        reduction.mpc.homogenize(correction)
        reduction.mpc.backsubstitution(correction)
        local_size = reduction.original_space.dofmap.index_map.size_local
        ghost_count = reduction.original_space.dofmap.index_map.num_ghosts
        block_size = int(reduction.original_space.dofmap.index_map_bs)
        original_array_size = int((local_size + ghost_count) * block_size)
        direction = correction.x.array[:original_array_size].copy()
    full_residual.destroy()
    right_hand_side.destroy()
    tangent.destroy()
    return direction, info


def _homogenize_mpc_vector(vector, mpc) -> None:
    """Zero slave rows in an augmented PETSc vector."""

    from petsc4py import PETSc
    with vector.localForm() as local:
        local.array_w[np.asarray(mpc.slaves, dtype=np.int32)] = 0.0
    vector.ghostUpdate(
        addv=PETSc.InsertMode.INSERT,
        mode=PETSc.ScatterMode.FORWARD,
    )


def _failed_affine_path(
    function,
    history,
    attempts,
    control,
    options,
    reporter,
    step_name,
    step_number,
    increment,
    total_attempts,
    target_factor,
    message,
    *,
    iteration=0,
    residual_norm=None,
):
    _emit(
        reporter,
        SolveEvent(
            "step_failed",
            step_name,
            step_number=step_number,
            increment=increment,
            attempt=total_attempts,
            target_factor=target_factor,
            iteration=iteration,
            residual_norm=residual_norm,
            message=message,
        ),
    )
    info = AffineLoadPathInfo(tuple(history), tuple(attempts), control)
    if options.error_if_not_converged:
        raise RuntimeError(message)
    function.x.scatter_forward()
    return function, info


def _normalized_output_factors(values) -> tuple[float, ...]:
    selected = tuple(float(value) for value in values)
    if any(not isfinite(value) or value <= 0.0 or value > 1.0 for value in selected):
        raise ValueError("Output factors must lie in the normalized interval (0, 1].")
    if any(right <= left for left, right in zip(selected, selected[1:])):
        raise ValueError("Output factors must be strictly increasing.")
    return selected


def _validate_fixed_affine_resume(
    control, accepted_factor: float, stop_factor: float
) -> None:
    nodes = (0.0, *tuple(float(value) for value in control.load_factors))
    tolerance = 1.0e-12
    if not any(abs(accepted_factor - value) <= tolerance for value in nodes):
        raise ValueError(
            "A fixed affine restart must begin at one of the declared load factors."
        )
    if not any(abs(stop_factor - value) <= tolerance for value in nodes[1:]):
        raise ValueError(
            "Affine solve(until=...) with fixed incrementation must stop at a "
            "declared load factor."
        )


def _next_fixed_affine_factor(control, accepted_factor: float) -> float:
    for value in control.load_factors:
        if float(value) > float(accepted_factor) + 1.0e-12:
            return float(value)
    raise RuntimeError("Fixed affine load path has no remaining increment.")


def _next_output_factor(values, current: float) -> float | None:
    for value in values:
        if value > current + 1.0e-12:
            return value
    return None


def _emit(reporter, event: SolveEvent) -> None:
    if reporter is None:
        return
    if hasattr(reporter, "emit"):
        reporter.emit(event)
    else:
        reporter(event)


def _finite_or_none(value):
    selected = float(value)
    return selected if np.isfinite(selected) else None


def _none_as_nan(value) -> float:
    return float("nan") if value is None else float(value)


def _residual_text(value) -> str:
    return f"{float(value):.6e}" if np.isfinite(value) else "non-finite"


def _assign_reconstructed(function, reduction, reduced_values) -> None:
    values = reduction.reconstruct(reduced_values)
    if values.size != function.x.array.size:
        raise RuntimeError(
            "Affine reconstruction size does not match the solution vector."
        )
    function.x.array[:] = values
    function.x.scatter_forward()


def _set_affine_operator_factor(operators, factor: float) -> None:
    """Synchronize load-dependent Operators with one trial/accepted coordinate."""

    for operator in operators:
        setter = getattr(operator, "set_load_factor", None)
        if setter is None:
            if getattr(operator, "has_prescribed_motion", False):
                raise TypeError(
                    "A moving affine Operator must implement set_load_factor()."
                )
            continue
        setter(factor)


def _assemble_affine_full_residual(residual_form, operators=(), *, require_tangent=True):
    """Assemble all Operators before MPC elimination.

    Newton retains full contributions for its next correction. Norm/work-only
    consumers may use an optional current-residual hook; unadapted Operators
    keep their existing evaluation. No tangent is returned in that mode.
    """

    from petsc4py import PETSc
    import dolfinx.fem.petsc as fem_petsc
    full = fem_petsc.assemble_vector(residual_form)
    contributions = []
    try:
        for operator in operators:
            current_residual = getattr(operator, "add_current_residual", None)
            if not require_tangent and callable(current_residual):
                current_residual(full)
                continue
            contribution = operator.evaluate()
            operator.add_residual(full, contribution)
            if require_tangent:
                contributions.append((operator, contribution))
    except BaseException:
        full.destroy()
        raise
    try:
        full.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
    except BaseException:
        full.destroy()
        raise
    return full, contributions


def _reduced_residual_norm(residual_form, transformation, operators=()) -> float:
    full, _ = _assemble_affine_full_residual(residual_form, operators, require_tangent=False)
    reduced = None
    try:
        reduced = transformation.createVecRight()
        transformation.multTranspose(full, reduced)
        return float(reduced.norm())
    finally:
        full.destroy()
        if reduced is not None:
            reduced.destroy()


def attach_nullspace(matrix, modes, *, rhs=None):
    """Attach explicit orthonormalized null modes (e.g. constant pressure).

    Modes use the assembled matrix layout; callers construct the physical
    modes after boundary elimination. No pressure dof is silently pinned.
    An optional RHS is checked for compatibility, not silently projected.
    The caller owns/destroys the returned PETSc NullSpace.
    """
    from petsc4py import PETSc
    basis = []
    space = None
    try:
        for mode in modes:
            vector = mode.copy()
            for previous in basis:
                vector.axpy(-previous.dot(vector), previous)
            norm = vector.norm()
            if not np.isfinite(norm) or norm <= 1e-14:
                vector.destroy()
                raise ValueError(
                    "Nullspace modes must be finite and linearly independent."
                )
            vector.scale(1.0 / norm)
            basis.append(vector)
        if not basis:
            raise ValueError("Provide at least one nullspace mode.")
        space = PETSc.NullSpace().create(vectors=basis, comm=matrix.comm)
        if not space.test(matrix):
            raise ValueError(
                "Declared nullspace is not a nullspace of the assembled constrained matrix."
            )
        if rhs is not None:
            # For the symmetric systems targeted here left and right modes coincide.
            if not matrix.isSymmetric(tol=1e-10):
                raise ValueError(
                    "RHS compatibility checking requires a symmetric matrix."
                )
            residual = max(abs(v.dot(rhs)) for v in basis)
            if residual > 1e-10 * max(rhs.norm(), 1.0):
                raise ValueError(
                    "RHS is incompatible with the nullspace; check boundary flux/load balance."
                )
        matrix.setNullSpace(space)
        return space
    except Exception:
        if space is not None:
            space.destroy()
        raise
    finally:
        for vector in basis:
            vector.destroy()

from ._continuation import ArcLengthOptions, ArcLengthPath
