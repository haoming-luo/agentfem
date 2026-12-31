# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Discrete problem and analysis-step containers for FEM workflows."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem
from mpi4py import MPI

from ._model_support import describe_record as _describe_asset
from . import assembly
from . import fields
from ._compute_learning import observed as _observed
from ._compute_learning import observed_system as _observed_system
from . import time
from ._solver_lifecycle import PreparedSolve
from .dynamics import ModalSolveInfo
from .diagnostics import PerformanceLedger
from .events import SolveEvent
from .constraints.affine import AffineConstraintDualHistory
from .kernel import dofs
from .operators.core import LumpedMassOperator
from ._problem_fields import reaction_field as _reaction_field
from .solvers import (
    AffineNewtonOptions,
    LinearStart,
    LinearSolverOptions,
    NewtonSolverOptions,
    NonlinearSolverOptions,
    prepare_linear_problem,
    prepare_mpc_linear_problem,
    solve_affine_nonlinear_path,
    solve_linear_problem,
    solve_nonlinear_problem,
)
from .state import (
    ExplicitDynamicsState,
    SecondOrderDynamicsState,
    TransientState,
    second_order_state,
)


if TYPE_CHECKING:
    from .mechanics.modal import ModalAnalysisStep


# Public compatibility types implemented by their current ownership modules.
# The documentation generator follows this explicit map; ordinary private
# imports remain private and are not inferred as API merely because imported.
_DOCUMENTED_REEXPORTS = {
    "PreparedSolve": "_solver_lifecycle",
    "AffineNonlinearVariationalProblem": "_nonlinear_problems",
    "IncrementalNonlinearVariationalProblem": "_nonlinear_problems",
    "LoadIncrementSnapshot": "_nonlinear_problems",
    "NonlinearLoadIncrementInfo": "_nonlinear_problems",
    "NonlinearLoadPathInfo": "_nonlinear_problems",
    "ExplicitDynamicsStep": "_transient_problems",
    "FirstOrderTransientStep": "_transient_problems",
    "ImplicitDynamicsStep": "_transient_problems",
}


if TYPE_CHECKING:
    from .mechanics.modal import ModalAnalysisStep


def __getattr__(name):
    if name == "ModalAnalysisStep":
        from .mechanics.modal import ModalAnalysisStep
        return ModalAnalysisStep
    raise AttributeError(name)


@dataclass
class FEMProblem:
    """Lightweight finite-element problem description.

    This object is intentionally descriptive: it helps humans and agents inspect
    a model without hiding weak forms, assembly, or solver choices.
    """

    name: str
    domain: object
    spaces: dict[str, object] = field(default_factory=dict)
    fields: dict[str, object] = field(default_factory=dict)
    materials: list[object] = field(default_factory=list)
    constraints: list[object] = field(default_factory=list)
    loads: list[object] = field(default_factory=list)
    boundary_models: list[object] = field(default_factory=list)
    forms: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        """Return a compact problem summary for logs or agent inspection."""

        return {
            "name": self.name,
            "topological_dim": self.domain.topology.dim,
            "geometric_dim": self.domain.geometry.dim,
            "spaces": tuple(self.spaces.keys()),
            "fields": tuple(self.fields.keys()),
            "materials": tuple(
                _describe_asset(material) for material in self.materials
            ),
            "constraints": tuple(_describe_asset(item) for item in self.constraints),
            "loads": tuple(_describe_asset(item) for item in self.loads),
            "boundary_models": tuple(
                _describe_asset(item) for item in self.boundary_models
            ),
            "forms": tuple(self.forms.keys()),
        }


@dataclass
class LinearVariationalProblem:
    """A standard linear variational problem, ``a(u, v) = L(v)``."""

    bilinear_form: object
    linear_form: object
    solution: object
    bcs: list = field(default_factory=list)
    solver_options: LinearSolverOptions | None = None
    last_solve_info: object | None = field(default=None, init=False)
    last_lifecycle_summary: dict[str, object] | None = field(default=None, init=False)

    def solve(self):
        """Assemble and solve the problem into ``solution``."""

        prepared = self.prepare()
        try:
            return self.solve_prepared(prepared)
        finally:
            prepared.close()

    def prepare(self) -> PreparedSolve:
        """Prepare the linear operator for one or more right-hand sides."""

        return prepare_linear_problem(
            self.bilinear_form,
            self.linear_form,
            self.solution,
            bcs=self.bcs,
            options=self.solver_options,
        )

    def solve_prepared(self, prepared: PreparedSolve):
        """Solve through a procedure-owned prepared numerical lifecycle."""

        solution = prepared.solve()
        self.last_solve_info = prepared.last_solve_info
        self.last_lifecycle_summary = dict(prepared.summary())
        return solution

    def solve_result(self, *, name: str = "linear_variational_result"):
        """Solve and wrap the solution in a scientific result object."""

        from .results._problem import from_linear_variational_problem
        from .results.performance import attach_performance

        started = perf_counter()
        solution = self.solve()
        solve_seconds = perf_counter() - started
        result_started = perf_counter()
        result = from_linear_variational_problem(
            self,
            solution,
            name=name,
        )
        return attach_performance(
            result,
            stages={
                "solve": solve_seconds,
                "result_assembly": perf_counter() - result_started,
                "total": perf_counter() - started,
            },
            solution=solution,
            source=self,
        )


class _SerialEffectiveProblem(LinearVariationalProblem):
    """Prepare the weighted operator terms of an implicit dynamic step."""

    def prepare(self) -> PreparedSolve:
        return self._prepare_serial(None)

    def _prepare_serial(self, plan):
        from .backends._serial_dynamics import PreparedEffectiveSystem

        return PreparedEffectiveSystem(
            self.bilinear_form, self.linear_form, self.solution, self.bcs, self.solver_options, plan=plan
        )


@dataclass
class LinearSystemProblem:
    """Engineering-level linear system problem, usually ``K x = F``."""

    system: object
    solution: object | None = None
    unknown: object | None = None
    bcs: list = field(default_factory=list)
    mpc_constraint: object | None = None
    solver_options: LinearSolverOptions | None = None
    last_solve_info: object | None = field(default=None, init=False)
    last_lifecycle_summary: dict[str, object] | None = field(default=None, init=False)

    def _precompiled_forms(self):
        yield self.system.lhs_form()
        yield self.system.rhs_form()

    @classmethod
    def from_operators(
        cls,
        K,
        F,
        *,
        unknown=None,
        solution=None,
        constraints=None,
        bcs=None,
        solver_options: LinearSolverOptions | None = None,
        name: str = "Kx_eq_F",
    ):
        """Create a linear-system problem from engineering notation."""

        from . import operators

        if isinstance(unknown, fields._NamedMixed) and solution is not None and solution is not unknown.value:
            raise ValueError("Use the mixed unknown's own solution field.")
        strong_bcs, mpc_constraint = _split_linear_constraints(
            constraints=constraints,
            bcs=bcs,
        )
        return cls(
            system=operators.linear_system(K, F, name=name),
            unknown=unknown,
            solution=solution,
            bcs=strong_bcs,
            mpc_constraint=mpc_constraint,
            solver_options=solver_options,
        )

    def _validate_start(self, start):
        if start is not None:
            from dolfinx import has_petsc
            if not isinstance(start, LinearStart):
                raise TypeError("Use solvers.LinearStart() or omit start.")
            from .backends._cudss import uses_cuda
            if not has_petsc or self.mpc_constraint is not None or uses_cuda(self.solver_options):
                raise NotImplementedError(
                    "AFM-LINEAR-INITIAL: checked starts require a PETSc system without MPC."
                )

    def solve(self, *, start: LinearStart | None = None):
        """Compile the system operators and solve into ``solution``."""

        self.last_solve_info = self.last_lifecycle_summary = None
        self._validate_start(start)
        prepared = self.prepare()
        try:
            return self.solve_prepared(prepared, start=start)
        finally:
            close = getattr(prepared, "close", None)
            if callable(close):
                close()

    def _prepare_serial(self, plan):
        from .backends._serial_linear import PreparedSerialLinear
        return PreparedSerialLinear.from_system(
            self.system, self._solution(), self.bcs, self.solver_options, self.mpc_constraint, plan=plan
        )

    def prepare(self) -> PreparedSolve:
        """Prepare the constant linear operator for one or more solves."""

        from dolfinx import has_petsc
        from .backends._cudss import uses_cuda
        if not has_petsc or uses_cuda(self.solver_options):
            return self._prepare_serial(None)
        solution = self._solution()
        if self.mpc_constraint is None:
            prepared = prepare_linear_problem(
                assembly.make_form(self.system.lhs_form()),
                assembly.make_form(self.system.rhs_form()),
                solution,
                bcs=self.bcs,
                options=self.solver_options,
            )
            if (getattr(self.system, "_mixed_units", False)
                    and self.solver_options in (None, LinearSolverOptions())):
                try:
                    prepared._equilibrate()
                except BaseException:
                    prepared.close()
                    raise
            return prepared
        return prepare_mpc_linear_problem(
            self.system.lhs_form(),
            self.system.rhs_form(),
            solution,
            self.mpc_constraint,
            bcs=self.bcs,
            options=self.solver_options,
            petsc_options_prefix="agentfem_linear_system_mpc_",
        )

    def solve_prepared(self, prepared: PreparedSolve, *, start: LinearStart | None = None):
        """Solve with a compatible prepared lifecycle and retain evidence."""

        self.last_solve_info = self.last_lifecycle_summary = None
        if start is None:
            solution = prepared.solve()
        else:
            self._validate_start(start)
            if getattr(prepared, "solution", None) is not self._solution():
                raise ValueError("Prepare the checked operator for this solution.")
            try:
                solution = prepared.solve_checked(
                    initial_guess=fields.unwrap(start.initial_guess),
                    source=start.source,
                    retry_from_zero=start.retry_from_zero,
                )
            except Exception:
                report = prepared.summary()
                if "checked_solve" in report and not report["checked_solve"]["accepted"]:
                    self.last_lifecycle_summary = report
                raise
        self.last_solve_info = prepared.last_solve_info
        self.last_lifecycle_summary = dict(prepared.summary())
        return solution

    @_observed_system
    def solve_result(self, *, name: str | None = None, start: LinearStart | None = None):
        """Solve and return a :class:`SimulationResult`."""

        from .results._problem import from_linear_system_problem
        from .results.performance import attach_performance

        started = perf_counter()
        solution = self.solve(start=start)
        solve_seconds = perf_counter() - started
        result_started = perf_counter()
        result = from_linear_system_problem(
            self,
            solution,
            name=name or getattr(self.system, "name", "linear_system_result"),
        )
        return attach_performance(
            result,
            stages={
                "solve": solve_seconds,
                "result_assembly": perf_counter() - result_started,
                "total": perf_counter() - started,
            },
            solution=solution,
            source=self,
        )

    def summary(self) -> dict[str, object]:
        """Return an inspectable K/F problem summary."""

        return {
            "kind": "linear_system_problem",
            "system": self.system.summary()
            if hasattr(self.system, "summary")
            else repr(self.system),
            "solution": getattr(self._solution(), "name", repr(self._solution())),
            "num_bcs": len(self.bcs),
            "constraint_provider": (
                None
                if self.mpc_constraint is None
                else _describe_asset(self.mpc_constraint)
            ),
            "solver": (
                self.last_lifecycle_summary["solver"]
                if self.last_lifecycle_summary and "solver" in self.last_lifecycle_summary
                else (self.solver_options or LinearSolverOptions()).summary()
            ),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
            "linear_lifecycle": self.last_lifecycle_summary,
        }

    def reaction_field(self, *, name: str = "RF"):
        """Return the unconstrained algebraic residual ``K u - F``.

        At converged free dofs this is zero up to solver tolerance; values at
        strongly constrained dofs are the nodal reactions. Weak, affine-MPC,
        and contact reactions require their own verified definitions.
        """

        from dolfinx import has_petsc
        solution = self._solution()
        if not has_petsc:
            from .backends._serial_linear import actions
            internal, applied = actions(self.system, solution)
            reaction = fem.Function(solution.function_space, name=name)
            reaction.x.array[:] = internal - applied
            return reaction

        import dolfinx.fem.petsc as fem_petsc
        from petsc4py import PETSc

        lhs = assembly.make_form(self.system.lhs_form())
        rhs = assembly.make_form(self.system.rhs_form())
        matrix = fem_petsc.assemble_matrix(lhs)
        matrix.assemble()
        external = fem_petsc.assemble_vector(rhs)
        external.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        residual = matrix.createVecLeft()
        matrix.mult(solution.x.petsc_vec, residual)
        residual.axpy(-1.0, external)
        reaction = fem.Function(solution.function_space, name=name)
        values = residual.array_r
        reaction.x.array[: len(values)] = values
        reaction.x.scatter_forward()
        residual.destroy()
        external.destroy()
        matrix.destroy()
        return reaction

    def _solution(self):
        if self.solution is not None:
            return self.solution
        if self.unknown is not None and hasattr(self.unknown, "value"):
            return self.unknown.value
        raise ValueError("LinearSystemProblem requires solution or unknown.")


@dataclass
class NonlinearVariationalProblem:
    """Nonlinear residual problem solved by SNES or serial Newton."""

    residual_form: object
    solution: object
    bcs: list = field(default_factory=list)
    jacobian_form: object | None = None
    solver_options: NonlinearSolverOptions | NewtonSolverOptions | None = None
    name: str = "nonlinear_problem"
    petsc_options_prefix: str = "agentfem_nonlinear_"
    procedure: object | None = None
    solution_unit: str | None = None
    last_solve_info: object | None = field(default=None, init=False)
    unknown: fields._NamedMixed | None = field(default=None, init=False, repr=False)
    _solve_workspace: object | None = field(default=None, init=False, repr=False, compare=False)

    def solve_ramp(self, *, start, target, subdivisions, set_load):
        """Track one equilibrium through intermediate Newton guesses.

        The caller supplies a reversible setter of the absolute load (including
        imposed values). Only the last solution is a physical station: keep all
        history coefficients frozen and commit them separately upon success.
        If any trial fails, restore the field and reapply the starting load.
        Use incremental_nonlinear instead when substeps should be committed.
        """
        from . import state, steps
        start, target = float(start), float(target)
        if not np.isfinite([start, target]).all() or not callable(set_load):
            raise ValueError("Require finite ramp endpoints and a load setter.")
        fractions = steps.fixed(subdivisions).load_factors
        old_info = self.last_solve_info
        try:
            with state.field_transaction(solution=self.solution):
                for s in fractions:
                    set_load(target if s == 1. else (1.-s)*start + s*target)
                    self.solve()
                    if (not self.last_solve_info.converged or
                            not np.isfinite(self.solution.x.array).all()):
                        raise RuntimeError("Equilibrium prediction did not converge.")
        except BaseException:
            self.last_solve_info = old_info
            set_load(start)
            raise
        return self.solution

    def _precompiled_forms(self):
        from .backends._newton import automatic_tangent

        yield self.residual_form
        if self.jacobian_form is not None:
            yield self.jacobian_form
        else:
            yield automatic_tangent(self.residual_form, self.solution)

    def solve(self):
        """Solve and return the live DOLFINx solution field."""

        return self._solve_with(self._solve_workspace or solve_nonlinear_problem)

    def _solve_with(self, solver):
        solution, info = solver(
            self.residual_form,
            self.solution,
            bcs=self.bcs,
            jacobian_form=self.jacobian_form,
            options=self.solver_options,
            petsc_options_prefix=self.petsc_options_prefix,
        )
        self.last_solve_info = info
        return solution

    def solve_result(self, *, output=None, strict_output: bool = False):
        """Solve and return a result with nonlinear convergence evidence."""

        from .results._problem import from_nonlinear_variational_problem
        from .results.performance import attach_performance

        started = perf_counter()
        solution = self.solve()
        if not self.last_solve_info.converged:
            raise RuntimeError("AFM-NEWTON-FAILED: cannot publish an unconverged solution.")
        solve_seconds = perf_counter() - started
        result_started = perf_counter()
        result = from_nonlinear_variational_problem(
            self,
            solution,
            output=output,
            strict_output=strict_output,
        )
        return attach_performance(
            result,
            stages={
                "solve": solve_seconds,
                "result_assembly": perf_counter() - result_started,
                "total": perf_counter() - started,
            },
            solution=solution,
            source=self,
        )

    def summary(self) -> dict[str, object]:
        from dolfinx import has_petsc
        from .solvers import newton

        options = self.solver_options
        if options is None:
            options = NonlinearSolverOptions() if has_petsc else newton()
        return {
            "kind": "nonlinear_variational_problem",
            "name": self.name,
            "solution": getattr(self.solution, "name", type(self.solution).__name__),
            "num_bcs": len(self.bcs),
            "solver": options.summary(),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
            "procedure": (None if self.procedure is None else self.procedure.summary()),
        }

    def reaction_field(self, *, name: str = "RF"):
        """Return the assembled nonlinear residual at the current solution."""

        return _reaction_field(self.residual_form, self.solution, name=name)


from ._nonlinear_problems import (
    AffineNonlinearVariationalProblem,
    IncrementalNonlinearVariationalProblem,
    LoadIncrementSnapshot,
    NonlinearLoadIncrementInfo,
    NonlinearLoadPathInfo,
)


@dataclass
class AnalysisStep:
    """Inspectable analysis step that owns one algebraic solve.

    The step is the public workflow layer between a ``Study`` and an algebraic
    problem. It records the analysis intent and method, but keeps K/C/F-style
    operators visible through ``system`` and ``problem``.
    """

    name: str
    problem: LinearSystemProblem
    study: object | None = None
    method: str = "direct_linear_solve"
    dt: float | None = None
    procedure: object | None = None
    result_field_factory: object | None = None
    constraint_assets: tuple[object, ...] = ()
    constraint_dual_provider: object | None = None
    # Result semantics belong to the public Step contract, not to projection
    # helpers. Keep this append-only for positional compatibility.
    result_units: dict[str, str | None] = field(default_factory=dict)
    result_work_basis: str = "mechanical"

    @property
    def system(self):
        """Return the engineering algebraic system used by this step."""

        return self.problem.system

    @property
    def bcs(self):
        """Return boundary conditions collected for this step."""

        return self.problem.bcs

    def solve(self, *, prepared=None, start: LinearStart | None = None):
        """Solve this analysis step, optionally from a checked linear start."""

        if start is not None:
            if prepared is None:
                return self.problem.solve(start=start)
            return self.problem.solve_prepared(prepared, start=start)
        if prepared is None:
            return self.problem.solve()
        return self.problem.solve_prepared(prepared)

    def reaction_field(self, *, name="RF"):
        """Delegate strong-constraint residual observations to the problem."""
        if self.constraint_dual_provider is not None:
            raise NotImplementedError("Strong-constraint reaction_field does not represent affine/MPC constraint duals.")
        return self.problem.reaction_field(name=name)

    @_observed
    def solve_result(
        self,
        *,
        output=None,
        fields=(),
        field_variables=None,
        strict_output: bool = False,
        metadata=None,
        start: LinearStart | None = None,
        moment_reference=None,
    ):
        """Solve while retaining the existing ``solve()`` return contract.

        ``solve()`` continues to return the live DOLFINx solution field for
        backwards compatibility.  This method returns the higher-level result
        container used by post-processing, campaigns, and datasets.  Model-
        generated static-solid steps add their standard derived fields after
        convergence; ``output=...`` writes the final field set in one call.
        ``field_variables=None`` requests the engineering defaults;
        ``field_variables=()`` deliberately suppresses all derived fields and
        returns only the primary solution.  A non-empty tuple overrides the
        default without exposing solver or projection plumbing in the model.
        For linear static systems, opt into a true-residual check with
        ``start=solvers.LinearStart()``; supply a field and source to start
        from an approximation instead of zero free degrees of freedom.

        For planar frame stiffness (kind="planar_frame", nodal Ux, Uy, Rz)
        and 3D beams, moment_reference is a common point in the reference
        geometry, defaulting to the origin. Resultants include nodal couples.
        """

        from .results._analysis_step import from_analysis_step
        from .results._thin_structure import beam_moment_reference
        from .results.performance import attach_performance

        moment_reference = beam_moment_reference(self, moment_reference)
        started = perf_counter()
        solution = self.problem.solve() if start is None else self.solve(start=start)
        solve_seconds = perf_counter() - started
        result_started = perf_counter()
        result = from_analysis_step(
            self,
            solution,
            output=output,
            fields=fields,
            field_variables=field_variables,
            strict_output=strict_output,
            metadata=metadata,
            moment_reference=moment_reference,
        )
        return attach_performance(
            result,
            stages={
                "solve": solve_seconds,
                "result_assembly_and_output": perf_counter() - result_started,
                "total": perf_counter() - started,
            },
            solution=solution,
            source=self,
        )

    def summary(self) -> dict[str, object]:
        """Return a compact, agent-readable step summary."""

        return {
            "kind": "analysis_step",
            "name": self.name,
            "study": _describe_asset(self.study) if self.study is not None else None,
            "method": self.method,
            "dt": self.dt,
            "problem": self.problem.summary(),
            "procedure": (None if self.procedure is None else self.procedure.summary()),
            "result_units": dict(self.result_units),
            "constraint_dual_provider": (
                None
                if self.constraint_dual_provider is None
                else getattr(
                    self.constraint_dual_provider,
                    "__name__",
                    type(self.constraint_dual_provider).__name__,
                )
            ),
        }


from ._transient_problems import (
    ExplicitDynamicsStep,
    FirstOrderTransientStep,
    ImplicitDynamicsStep,
)


def solve_nodal_blocks(blocks, *, coordinates, prescribed, residual_tolerance=1.e-9,
                       interface="matching"):
    """Solve scalar blocks with common input IDs, all linear or all quadratic.

    Each (unknown, stiffness, load) uses one cell family, built via
    mesh.from_arrays with the same coordinate table and Basix ordering.
    A boundary mesh may contribute just a load. Use None for absent terms.
    Prescribed values map input vertex IDs to scalars. Returns nodal values
    and reactions in input order, and the scaled free-DOF residual norm.
    Fields are updated only after equilibrium is verified.

    Serial real sparse direct solution. The caller supplies conforming
    interfaces, including load skins. Split quadrilateral faces are
    rejected by default. For linear blocks only, interface="affine"
    restricts planar convex split faces to a common affine trace, changing
    the approximation space. Choose "vertices_only" only for a deliberately
    nonconforming comparison. No proximity merge or mortar tie.

    Alternatively, pass only operators.scalar_nodal_block objects. These
    include edge nodes. For a deliberately nonmatching quadrilateral vs
    triangle trace, interface="shared_nodes" ties only identical node IDs.
    """
    from .backends._conforming import solve_blocks
    from .mesh.neighborhood import _affine_trace_rows, _split_quad_faces
    from .mesh._quadratic import _check_traces
    from .operators._nodal_block import ScalarNodalBlock
    from .spaces import locate_input_nodes

    points = np.asarray(coordinates)
    if (np.ma.isMaskedArray(coordinates) or points.ndim != 2
            or not len(points) or points.dtype.kind not in "fiu"
            or not np.isfinite(points).all()):
        raise ValueError("Provide a finite common coordinate table.")
    if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError("Expected a positive finite residual tolerance.")
    fixed = {}
    for node, value in prescribed.items():
        if (isinstance(node, bool) or not isinstance(node, (int, np.integer))
                or not 0 <= node < len(points) or np.asarray(value).ndim
                or np.asarray(value).dtype.kind not in "fiu" or not np.isfinite(value)):
            raise ValueError("Invalid prescribed node or value.")
        fixed[int(node)] = float(value)
    blocks = tuple(blocks)
    quadratic = any(isinstance(block, ScalarNodalBlock) for block in blocks)
    choices = ("matching", "shared_nodes") if quadratic else ("matching", "affine", "vertices_only")
    if interface not in choices:
        raise ValueError(f"Choose {' or '.join(choices)} for the block interface.")
    terms, updates = [], []
    covered = np.zeros(len(points), dtype=bool)
    for block in blocks:
        if quadratic:
            if not isinstance(block, ScalarNodalBlock):
                raise ValueError("Do not mix vertex and quadratic nodal blocks.")
            nodes = block.nodes
            if nodes[-1] >= len(points) or not np.array_equal(block.coordinates, points[nodes]):
                raise ValueError("Block nodes do not match the common coordinate table.")
            if block.matrix is not None:
                covered[nodes] = True
            terms.append((nodes, block if block.matrix is not None else None,
                          block if block.rhs is not None else None))
            continue
        field, stiffness, load = block
        V = field.space
        domain = V.mesh
        if field.value.ufl_shape or domain.comm.size != 1:
            raise ValueError("Use serial scalar vertex fields.")
        if stiffness is None and load is None:
            raise ValueError("An empty block contributes no equation.")
        for operator, arity in ((stiffness, 2), (load, 1)):
            if operator is not None:
                args = operator.expression.arguments()
                if len(args) != arity or any(a.ufl_function_space() != V for a in args):
                    raise ValueError("Each term must act on its declared field space.")
        indices = domain.geometry.input_global_indices
        if (np.any(indices < 0) or np.any(indices >= len(points))
                or not np.array_equal(domain.geometry.x[:, :domain.geometry.dim], points[indices])):
            raise ValueError("Block vertices do not match the common coordinate table.")
        size = V.dofmap.index_map.size_local
        if len(indices) != size or len(np.unique(indices)) != size:
            raise ValueError("Each scalar vertex DOF needs one unique input node.")
        mapping = np.empty(size, dtype=np.int64)
        mapping[locate_input_nodes(V, indices)] = indices
        if stiffness is not None:
            covered[mapping] = True
        terms.append((mapping, stiffness, load))
        updates.append((field.value, mapping))
    if not covered.all():
        raise ValueError("Every input vertex needs a stiffness contribution.")
    split = []
    if quadratic:
        split = _check_traces(blocks, matching=interface == "matching")
    elif interface != "vertices_only":
        split = _split_quad_faces(function.function_space for function, _ in updates)
    if split and interface == "matching":
        raise ValueError(
            f"AFM-BLOCK-TRACE: {len(split)} quadrilateral face(s) meet triangular "
            f"traces, starting at input nodes {split[0]}. Match the face diagonals; "
            "sharing corner values alone does not enforce continuity."
        )
    trace = _affine_trace_rows(points, split) if split else None
    values, _, reactions, _, error = solve_blocks(
        terms, len(points), fixed, residual_tolerance, check_constant_mode=True, trace=trace)
    for function, mapping in updates:
        function.x.array[:] = values[mapping]
    return values, reactions, error


def linear_system(
    K,
    F,
    *,
    unknown=None,
    solution=None,
    constraints=None,
    bcs=None,
    solver_options: LinearSolverOptions | None = None,
    name: str = "Kx_eq_F",
) -> LinearSystemProblem:
    """Create a ``K x = F`` problem without exposing variational boilerplate."""

    return LinearSystemProblem.from_operators(
        K,
        F,
        unknown=unknown,
        solution=solution,
        constraints=constraints,
        bcs=bcs,
        solver_options=solver_options,
        name=name,
    )


def linear_static(
    K,
    F,
    *,
    study=None,
    unknown=None,
    solution=None,
    constraints=None,
    bcs=None,
    solver_options: LinearSolverOptions | None = None,
    result_field_factory=None,
    result_units=None,
    name: str = "linear_static",
) -> AnalysisStep:
    """Create a linear static analysis step in ``K x = F`` notation."""

    _require_study_analysis(study, "linear_static")
    problem = linear_system(
        K,
        F,
        unknown=unknown,
        solution=solution,
        constraints=constraints,
        bcs=bcs,
        solver_options=solver_options,
        name=name,
    )
    from . import procedures

    return AnalysisStep(
        name=name,
        study=study,
        problem=problem,
        method="linear_static",
        procedure=procedures.linear_static(),
        result_field_factory=result_field_factory,
        constraint_assets=tuple(_as_list(constraints)),
        result_units={} if result_units is None else dict(result_units),
    )


def nonlinear(
    residual,
    solution,
    *,
    jacobian=None,
    constraints=None,
    bcs=None,
    solver_options: NonlinearSolverOptions | NewtonSolverOptions | None = None,
    name: str = "nonlinear",
    petsc_options_prefix: str = "agentfem_nonlinear_",
) -> NonlinearVariationalProblem:
    """Accept raw UFL or named operators; omit J for automatic differentiation.

    For named mixed scalars, build the residual with w.value and pass w as
    solution to retain separate field names and independent result snapshots.
    """

    from . import operators, procedures

    def expression(term, role):
        if not isinstance(term, operators.OperatorForm):
            return term
        term.check()
        if term.role != role:
            raise ValueError(f"Expected role={role!r} for {term.name!r}, got {term.role!r}.")
        return term.expression

    problem = NonlinearVariationalProblem(
        residual_form=expression(residual, "residual"),
        jacobian_form=expression(jacobian, "matrix"),
        solution=fields.unwrap(solution),
        bcs=_collect_bcs(constraints=constraints, bcs=bcs),
        solver_options=solver_options,
        name=name,
        petsc_options_prefix=petsc_options_prefix,
        procedure=procedures.nonlinear_static(),
    )
    if isinstance(solution, fields._NamedMixed):
        problem.unknown = solution
    return problem


def incremental_nonlinear(
    residual,
    solution,
    *,
    factor,
    value_path,
    update_load=None,
    acceptance_check=None,
    jacobian=None,
    incrementation=None,
    constraints=None,
    constraint_assets=(),
    bcs=None,
    solver_options: NonlinearSolverOptions | NewtonSolverOptions | None = None,
    output_every: int | None = 1,
    checkpoint_policy=None,
    checkpoint_identity=None,
    progress=True,
    status_file=None,
    name: str = "incremental_nonlinear",
    petsc_options_prefix: str = "agentfem_incremental_nonlinear_",
) -> IncrementalNonlinearVariationalProblem:
    """Create standard-BC nonlinear equilibrium over a normalized load path."""

    from . import procedures
    from . import steps as step_controls

    return IncrementalNonlinearVariationalProblem(
        residual_form=residual,
        jacobian_form=jacobian,
        solution=solution,
        factor=factor,
        value_path=value_path,
        update_load=update_load,
        acceptance_check=acceptance_check,
        bcs=_collect_bcs(constraints=constraints, bcs=bcs),
        constraint_assets=tuple(constraint_assets),
        incrementation=step_controls.normalize(incrementation),
        solver_options=solver_options,
        output_every=output_every,
        checkpoint_policy=checkpoint_policy,
        checkpoint_identity=checkpoint_identity,
        progress=progress,
        status_file=status_file,
        name=name,
        petsc_options_prefix=petsc_options_prefix,
        procedure=procedures.nonlinear_static(),
    )


def affine_nonlinear(
    residual,
    solution,
    *,
    jacobian,
    constraint,
    load_factors=None,
    incrementation=None,
    solver_options: AffineNewtonOptions | NewtonSolverOptions | None = None,
    output_every: int | None = 1,
    output_factors=(),
    state_transaction=None,
    full_space_operators=(),
    checkpoint_policy=None,
    acceptance_check=None,
    inelastic_increment_measure: str | None = None,
    progress=True,
    status_file=None,
    name: str = "affine_nonlinear",
    procedure=None,
) -> AffineNonlinearVariationalProblem:
    """Create a nonlinear problem reduced by an affine constraint map.

    An opted-in serial Procedure may name a finite nonnegative accepted
    increment measure returned by ``acceptance_check``. It must have the same
    meaning and units as ``maximum_inelastic_increment``; naming a field does
    not validate a constitutive model or its path accuracy.
    """

    from . import procedures

    if getattr(incrementation, "inelastic_prediction_safety", None) is not None:
        from . import steps as step_controls

        step_controls.normalize(
            incrementation, load_factors=load_factors,
            inelastic_feedback=(
                callable(acceptance_check)
                and isinstance(inelastic_increment_measure, str)
                and bool(inelastic_increment_measure.strip())
                and (solution.value if hasattr(solution, "value") else solution).function_space.mesh.comm.size == 1
            ),
        )
    return AffineNonlinearVariationalProblem(
        residual_form=residual,
        jacobian_form=jacobian,
        solution=solution,
        constraint=constraint,
        load_factors=(
            None
            if load_factors is None
            else tuple(float(value) for value in load_factors)
        ),
        incrementation=incrementation,
        solver_options=solver_options,
        output_every=(None if output_every is None else int(output_every)),
        output_factors=tuple(float(value) for value in output_factors),
        state_transaction=state_transaction,
        full_space_operators=tuple(full_space_operators),
        checkpoint_policy=checkpoint_policy,
        acceptance_check=acceptance_check,
        inelastic_increment_measure=inelastic_increment_measure,
        progress=progress,
        status_file=status_file,
        name=name,
        procedure=(
            procedures.nonlinear_static(stateful=state_transaction is not None)
            if procedure is None
            else procedure
        ),
    )


def first_order_transient(
    *,
    capacity,
    stiffness,
    history,
    source=None,
    dt: float,
    study=None,
    unknown=None,
    solution=None,
    constraints=None,
    bcs=None,
    solver_options: LinearSolverOptions | None = None,
    name: str = "first_order_transient_step",
    method: str = "implicit_euler",
) -> AnalysisStep:
    """Create a first-order transient step.

    This builds the common implicit Euler system
    ``(C / dt + K) x_next = C x_previous / dt + Q`` while keeping ``C``, ``K``,
    history, and source as explicit operator-level inputs.
    """

    from . import operators

    _require_study_analysis(study, "first_order_transient")
    if dt <= 0.0:
        raise ValueError("first_order_transient requires dt > 0.")

    target = solution if solution is not None else unknown
    try:
        target_function = fields.unwrap(target)
        inverse_dt = fem.Constant(
            target_function.function_space.mesh,
            default_scalar_type(1.0 / dt),
        )
    except (AttributeError, TypeError):
        # Preserve compatibility for symbolic construction without a concrete
        # target field. Executable problems use the Constant route so changing
        # dt values do not create distinct compiled form signatures.
        inverse_dt = 1.0 / dt

    C_over_dt = operators.scale(
        capacity,
        inverse_dt,
        name="C_over_dt",
        kind=f"{method}_capacity_over_dt",
    )
    history_over_dt = operators.scale(
        history,
        inverse_dt,
        name="F_history_over_dt",
        kind=f"{method}_history_over_dt",
    )
    lhs = operators.combine(
        C_over_dt,
        stiffness,
        name="K_effective",
        kind=f"{method}_lhs",
    )
    rhs_terms = (history_over_dt,) if source is None else (history_over_dt, source)
    rhs = operators.combine(
        *rhs_terms,
        name="F_effective",
        kind=f"{method}_rhs",
    )
    problem = linear_system(
        lhs,
        rhs,
        unknown=unknown,
        solution=solution,
        constraints=constraints,
        bcs=bcs,
        solver_options=solver_options,
        name=name,
    )
    from . import procedures

    return AnalysisStep(
        name=name,
        study=study,
        problem=problem,
        method=method,
        dt=dt,
        procedure=procedures.implicit_euler(),
    )


def first_order_transient_run(
    *,
    capacity,
    stiffness,
    history,
    current,
    previous,
    dt: float,
    steps: int,
    source=None,
    study=None,
    constraints=None,
    bcs=None,
    solver_options: LinearSolverOptions | None = None,
    update_load=None,
    save_every: int | None = None,
    print_every: int | None = None,
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    operator_policy: str = "auto",
    name: str = "first_order_transient",
) -> FirstOrderTransientStep:
    """Create an executable implicit-Euler time step and loop."""

    from . import procedures
    from .diagnostics import ThermalBalanceMonitor
    from ._operator_lifecycle import bind_operator_inputs

    update_load = bind_operator_inputs(
        update_load, capacity, stiffness,
        comm=fields.unwrap(current).function_space.mesh.comm, policy=operator_policy,
    )
    if steps <= 0:
        raise ValueError("first_order_transient_run requires steps > 0.")
    problem = first_order_transient(
        capacity=capacity,
        stiffness=stiffness,
        history=history,
        source=source,
        dt=dt,
        study=study,
        solution=current,
        constraints=constraints,
        bcs=bcs,
        solver_options=solver_options,
        name=name,
    )
    return FirstOrderTransientStep(
        name=name,
        problem=problem,
        current=current,
        previous=previous,
        dt=float(dt),
        steps=int(steps),
        study=study,
        update_load=update_load,
        save_every=save_every,
        print_every=print_every,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint_policy,
        operator_policy=operator_policy,
        procedure=procedures.implicit_euler(),
        history_monitor=ThermalBalanceMonitor(
            capacity=capacity,
            stiffness=stiffness,
            source=source,
            dt=float(dt),
        ),
    )


def nonlinear_first_order_transient_run(
    *,
    residual,
    jacobian=None,
    current,
    previous,
    dt: float,
    steps: int,
    study=None,
    constraints=None,
    bcs=None,
    solver_options: NonlinearSolverOptions | NewtonSolverOptions | None = None,
    update_load=None,
    save_every: int | None = None,
    print_every: int | None = None,
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    operator_policy: str = "auto",
    history_monitor=None,
    name: str = "nonlinear_first_order_transient",
    petsc_options_prefix: str = "agentfem_nonlinear_transient_",
) -> FirstOrderTransientStep:
    """Advance an integrated implicit-Euler residual, differentiating it if jacobian is omitted.

    Include the storage term in residual, using distinct current and previous
    functions on the same space. update_load(t) must also accept the last
    accepted time on rollback. The step copies current to previous on success.
    For mixed scalars pass current=w and previous=w.value.copy(), after
    setting initial data. Build the residual with ufl.split(w.value).
    """

    from . import procedures

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("nonlinear_first_order_transient_run requires dt > 0.")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError("nonlinear_first_order_transient_run requires steps > 0.")
    live, previous = fields.unwrap(current), fields.unwrap(previous)
    if (live.function_space != previous.function_space
            or np.shares_memory(live.x.array, previous.x.array)):
        raise ValueError("Use distinct current and previous functions on the same space.")
    from ._operator_lifecycle import bind_operator_inputs

    update_load = bind_operator_inputs(
        update_load, comm=live.function_space.mesh.comm, policy=operator_policy,
    )
    procedure = procedures.implicit_euler(nonlinear=True)
    problem = nonlinear(
        residual, current, jacobian=jacobian, constraints=constraints, bcs=bcs,
        solver_options=solver_options,
        name=name,
        petsc_options_prefix=petsc_options_prefix,
    )
    problem.procedure = procedure
    return FirstOrderTransientStep(
        name=name,
        problem=problem,
        current=live,
        previous=previous,
        dt=float(dt),
        steps=int(steps),
        study=study,
        update_load=update_load,
        save_every=save_every,
        print_every=print_every,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint_policy,
        operator_policy=operator_policy,
        procedure=procedure,
        history_monitor=history_monitor,
    )


def explicit_dynamics(
    *,
    state,
    integrator,
    residual,
    stiffness=None,
    dt: float,
    steps: int,
    study=None,
    prescribed=(),
    constraints=(),
    update_load=None,
    save_every: int | None = None,
    print_every: int | None = None,
    history_every: int = 1,
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    history_monitor=None,
    stability=None,
    name: str = "explicit_dynamics",
) -> ExplicitDynamicsStep:
    """Create a second-order explicit dynamics step."""

    _require_study_analysis(study, "second_order_dynamics")
    if dt <= 0.0:
        raise ValueError("explicit_dynamics requires dt > 0.")
    if steps <= 0:
        raise ValueError("explicit_dynamics requires steps > 0.")
    if int(history_every) <= 0:
        raise ValueError("explicit_dynamics history_every must be positive.")
    validate_time_increment = getattr(residual, "validate_time_increment", None)
    if callable(validate_time_increment):
        validate_time_increment(dt)
    from . import procedures
    from .diagnostics import MechanicalEnergyMonitor

    return ExplicitDynamicsStep(
        name=name,
        study=study,
        state=state,
        integrator=integrator,
        residual=residual,
        history_monitor=(
            MechanicalEnergyMonitor(
                mass=integrator.mass,
                stiffness=stiffness,
            )
            if history_monitor is None
            else history_monitor
        ),
        stability=stability,
        prescribed=tuple(_as_list(prescribed)),
        constraints=tuple(_as_list(constraints)),
        update_load=update_load,
        dt=dt,
        steps=int(steps),
        save_every=None if save_every is None else int(save_every),
        print_every=None if print_every is None else int(print_every),
        history_every=int(history_every),
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint_policy,
        procedure=procedures.central_difference(),
    )


def modal_analysis(
    *,
    target,
    mass,
    stiffness,
    modes: int,
    study=None,
    constraints=(),
    bcs=None,
    target_frequency: float | None = None,
    tolerance: float = 1.0e-9,
    maximum_iterations: int = 1000,
    rigid_mode_tolerance: float = 1.0e-10,
    name: str = "modal_analysis",
) -> ModalAnalysisStep:
    """Create an undamped linear structural modal analysis."""

    from . import procedures

    from .mechanics.modal import ModalAnalysisStep

    _require_study_analysis(study, "modal")
    return ModalAnalysisStep(
        name=name,
        target=target,
        stiffness=stiffness,
        mass=mass,
        modes=modes,
        study=study,
        constraints=tuple(_as_list(constraints)),
        bcs=tuple(_as_list(bcs)),
        target_frequency=target_frequency,
        tolerance=float(tolerance),
        maximum_iterations=maximum_iterations,
        rigid_mode_tolerance=float(rigid_mode_tolerance),
        procedure=procedures.modal(),
    )


def _effective_problem(terms, force, solution, bcs, options):
    """Build either initial equilibrium or a Newmark corrector from the same terms."""
    from dolfinx import has_petsc
    from .backends._cudss import uses_cuda

    rhs = None if force is None else force.expression
    if not has_petsc or uses_cuda(options):
        return _SerialEffectiveProblem(terms, rhs, solution, bcs, options)
    lhs = sum(weight * form for form, weight, _, _ in terms if weight)
    for form, _, weight, predictor in terms:
        if weight:
            term = weight * ufl.action(form, predictor)
            rhs = -term if rhs is None else rhs - term
    return LinearVariationalProblem(
        assembly.make_form(lhs), assembly.make_form(rhs), solution, bcs, options
    )


def second_order_transient_run(
    system, *, current, initial_velocity=None, dt: float, steps: int,
    constraints=(), bcs=None, update_load=None, solver_options=None,
    progress=True, save_every=None, checkpoint_policy=None,
    name: str = "second_order_transient",
) -> ImplicitDynamicsStep:
    """Advance M u_tt + C u_t + K u = F(t) by average-acceleration Newmark.

    Pass operators.second_order_system(M, K, C, F) on one scalar or vector
    space. Set current.value to u(0); initial_velocity is an interpolation
    callable or same-space function (default zero). Fixed Dirichlet data
    must match u(0) and have zero velocity. Omit F for free vibration.

    Construction calls update_load(0.) and solves for the initial acceleration.
    Only the load may vary. step.solve_result() registers the primary field.
    Read derivatives from step.state.v.value and step.state.a.value, or pass
    output="wave.xdmf" to solve_result to save all three fields together.
    Quadratic energies assume symmetric mass and stiffness.
    """
    from .state import second_order_state
    from ._second_order import InitialBalance, initialize, fixed_load_update

    if (not np.isfinite(dt) or dt <= 0 or isinstance(steps, bool)
            or not isinstance(steps, (int, np.integer)) or steps <= 0):
        raise ValueError("Expected finite dt > 0 and a positive integer number of steps.")
    system.check()
    value = fields.unwrap(current)
    state = second_order_state(
        value, displacement_name=value.name, velocity_name=f"{value.name}_t",
        acceleration_name=f"{value.name}_tt",
    )
    supports = _collect_bcs(constraints=constraints, bcs=bcs)
    initialize(system, state, fields.unwrap(initial_velocity), supports)
    update = fixed_load_update(system, state, supports, update_load)
    step = implicit_dynamics(
        state=state, mass=system.M, damping=system.C, stiffness=system.K,
        force=system.F, dt=dt, steps=steps, bcs=supports, update_load=update,
        solver_options=solver_options, progress=progress, save_every=save_every,
        checkpoint_policy=checkpoint_policy, name=name,
    )
    InitialBalance(system.M, system.K, system.C, system.F).apply(step)
    return step


def implicit_dynamics(
    *,
    state,
    mass,
    stiffness,
    force,
    damping=None,
    dt: float,
    steps: int,
    parameters=None,
    study=None,
    constraints=(),
    bcs=None,
    solver_options: LinearSolverOptions | None = None,
    update_load=None,
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    save_every: int | None = None,
    print_every: int | None = None,
    operator_policy: str = "auto",
    name: str = "implicit_dynamics",
) -> ImplicitDynamicsStep:
    """Create a linear Newmark or generalized-alpha dynamics step.

    Strong constraints are imposed as zero acceleration. This is correct for
    time-invariant prescribed displacements; moving supports require a
    prescribed kinematic-history object and are rejected by the future
    validation layer rather than silently approximated here.
    """

    from . import procedures
    from .diagnostics import MechanicalEnergyMonitor
    from .time import implicit as implicit_time

    _require_study_analysis(study, "second_order_dynamics")
    if dt <= 0.0 or steps <= 0:
        raise ValueError("implicit_dynamics requires dt > 0 and steps > 0.")
    selected = implicit_time.newmark() if parameters is None else parameters
    am = selected.alpha_m
    af = selected.alpha_f
    beta = selected.beta
    gamma = selected.gamma
    V = state.a.value.function_space
    u_predictor = fem.Function(V, name="DisplacementPredictor")
    v_predictor = fem.Function(V, name="VelocityPredictor")
    u_alpha_predictor = fem.Function(V, name="DisplacementAlphaPredictor")
    v_alpha_predictor = fem.Function(V, name="VelocityAlphaPredictor")
    # Each term contributes to the effective matrix and the predictor force.
    # Share the time-discretization coefficients between both assembly paths.
    terms = [(mass.expression, 1.0 - am, am, state.a.value)]
    if damping is not None:
        terms.append((damping.expression, (1.0 - af) * gamma * dt, 1., v_alpha_predictor))
    terms.append((stiffness.expression, (1.0 - af) * beta * dt**2, 1., u_alpha_predictor))
    from ._operator_lifecycle import bind_operator_inputs

    update_load = bind_operator_inputs(
        update_load, mass, damping, stiffness, comm=V.mesh.comm, policy=operator_policy,
    )
    source_bcs = _collect_bcs(constraints=constraints, bcs=bcs)
    acceleration_bcs = _zero_kinematic_bcs(source_bcs)
    problem = _effective_problem(
        terms, force, state.a_next.value, acceleration_bcs, solver_options
    )
    step = ImplicitDynamicsStep(
        name=name,
        state=state,
        problem=problem,
        parameters=selected,
        dt=float(dt),
        steps=int(steps),
        displacement_predictor=u_predictor,
        velocity_predictor=v_predictor,
        displacement_alpha_predictor=u_alpha_predictor,
        velocity_alpha_predictor=v_alpha_predictor,
        study=study,
        update_load=update_load,
        save_every=save_every,
        print_every=print_every,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint_policy,
        operator_policy=operator_policy,
        history_monitor=MechanicalEnergyMonitor(
            mass=mass,
            stiffness=stiffness,
        ),
        procedure=(
            procedures.newmark()
            if selected.method == "newmark"
            else procedures.generalized_alpha()
        ),
    )
    # The corrector only knows about zero accelerations, not the prescribed u.
    step._fixed_supports = tuple(source_bcs)
    # The low-level caller supplies u, v and a. Keep the original operators
    # for transactional input updates, not a second initial acceleration solve.
    from ._second_order import InitialBalance

    step._initial_balance = InitialBalance(
        mass, stiffness, damping, force, prescribed_motion=True,
    )
    return step


def _zero_kinematic_bcs(source_bcs) -> list:
    """Return homogeneous kinematic derivatives without changing BC identity.

    A component Dirichlet condition belongs to a scalar subspace even though
    its dof indices address the parent vector.  Rebuilding it on the parent
    space expands every stored scalar index across the vector block and
    over-constrains the dynamics problem.  The DOLFINx boundary condition is
    therefore the source of truth for both its constrained space and its
    owned/ghost dof partition.
    """

    result = []
    for source in source_bcs:
        source_dofs, source_owned = source.dof_indices()
        constrained_space = source.function_space
        source_value = source.g
        # dof_indices() returns scalar indices. Both constructors expect blocks.
        block_size = int(constrained_space.dofmap.bs)
        blocked_dofs = (source_dofs if block_size == 1 else
                        np.unique(source_dofs // block_size).astype(source_dofs.dtype, copy=False))
        if hasattr(source_value, "value"):
            value = np.zeros_like(np.asarray(source_value.value))
            zero = fem.dirichletbc(value, blocked_dofs, constrained_space)
        elif hasattr(source_value, "x"):
            # Function-valued data are used by spatially varying prescribed
            # motion.  Construct the matching C++ Function directly because
            # ``DirichletBC.function_space`` is the wrapped DOLFINx space.
            value = type(source_value)(constrained_space)
            zero_cpp = type(source._cpp_object)(value, blocked_dofs)
            zero = fem.DirichletBC(zero_cpp)
        else:  # pragma: no cover - unsupported third-party DOLFINx value
            raise TypeError(
                "AFM-DYNAMICS-BC-001: cannot construct a zero kinematic "
                f"condition from {type(source_value).__name__}."
            )
        zero_dofs, zero_owned = zero.dof_indices()
        if source_owned != zero_owned or not np.array_equal(source_dofs, zero_dofs):
            raise RuntimeError(
                "AFM-DYNAMICS-BC-002: zero kinematic reconstruction changed "
                "the constrained dof identity."
            )
        result.append(zero)
    return result


def _collect_bcs(*, constraints=None, bcs=None) -> list:
    result = []
    if bcs is not None:
        result.extend(_as_list(bcs))
    if constraints is not None:
        for item in _as_list(constraints):
            if hasattr(item, "bcs"):
                result.extend(item.bcs)
            elif hasattr(item, "bc"):
                result.append(item.bc)
            else:
                raise TypeError(
                    "AFM-CONSTRAINT-PROCEDURE-001: implicit dynamics received "
                    f"{type(item).__name__}, which is not a strong Dirichlet "
                    "constraint. Run model.check() and select an exact affine/MPC "
                    "backend for non-Dirichlet kinematic relations."
                )
    return result


def _split_linear_constraints(
    *, constraints=None, bcs=None
) -> tuple[list, object | None]:
    """Separate strong data from one exact-MPC linear lowering provider.

    A linear system has two distinct assembly contracts: ordinary Dirichlet
    elimination and exact multi-point elimination.  Keeping the split here
    prevents a public MPC asset from being mistaken for a boundary condition,
    while unknown constraint providers continue to fail before assembly.
    """

    from . import constraints as constraint_api

    strong_bcs = [] if bcs is None else list(_as_list(bcs))
    exact_mpc = []
    for item in constraint_api.constraint_assets(constraints):
        capability = constraint_api.constraint_capabilities(item)
        if (
            capability is not None
            and capability.enforcement == "exact_multi_point_constraint"
        ):
            if not hasattr(item, "backend"):
                raise TypeError(
                    "AFM-CONSTRAINT-MPC-001: an exact-MPC provider must expose "
                    "its assembled backend through a `backend` attribute."
                )
            exact_mpc.append(item)
        elif hasattr(item, "bcs"):
            strong_bcs.extend(item.bcs)
        elif hasattr(item, "bc"):
            strong_bcs.append(item.bc)
        elif callable(getattr(item, "dof_indices", None)):
            strong_bcs.append(item)
        else:
            raise TypeError(
                "AFM-CONSTRAINT-PROCEDURE-001: linear analysis received "
                f"{type(item).__name__}, which has no supported strong or "
                "exact-MPC lowering contract. Run model.check() and select a "
                "compatible constraint provider."
            )
    if len(exact_mpc) > 1:
        names = tuple(
            str(getattr(item, "name", type(item).__name__)) for item in exact_mpc
        )
        raise ValueError(
            "AFM-CONSTRAINT-MPC-002: one linear system can consume exactly one "
            f"exact MPC provider; received {names!r}. Combine the relations in "
            "one provider before constructing the step."
        )
    return strong_bcs, (None if not exact_mpc else exact_mpc[0])


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _require_study_analysis(study, analysis: str) -> None:
    if study is not None and hasattr(study, "require"):
        study.require(analysis=analysis)
