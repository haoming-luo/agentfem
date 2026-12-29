# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Incremental and affine nonlinear procedure implementations.

The stable factories remain in `agentfem.problems`. This module owns
load-path advancement, accepted/trial state transactions, cutback, nonlinear
checkpointing, and accepted-increment snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dolfinx import fem
from mpi4py import MPI
from dolfinx import default_scalar_type

from . import checkpointing
from ._mpi_collectives import object_allgather
from ._problem_fields import reaction_field as _reaction_field
from .constraints.affine import AffineConstraintDualHistory
from .constraints.history import ConstraintDualHistory
from .events import SolveEvent
from .solvers import (
    AffineNewtonOptions,
    NewtonSolverOptions,
    NonlinearSolverOptions,
    _set_affine_operator_factor,
    _variational_options,
    _variational_sequence,
    solve_affine_nonlinear_path,
    solve_nonlinear_problem,
)


@dataclass(frozen=True)
class NonlinearLoadIncrementInfo:
    """Convergence evidence for one ordinary nonlinear load increment."""

    increment: int
    attempt: int
    start_load_factor: float
    load_factor: float
    converged: bool
    iterations: int
    residual_norm: float
    converged_reason: int
    message: str = ""
    checks: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "increment": self.increment,
            "attempt": self.attempt,
            "start_load_factor": self.start_load_factor,
            "load_factor": self.load_factor,
            "increment_size": self.load_factor - self.start_load_factor,
            "converged": self.converged,
            "iterations": self.iterations,
            "residual_norm": (
                float(self.residual_norm) if np.isfinite(self.residual_norm) else None
            ),
            "converged_reason": self.converged_reason,
            "message": self.message,
            "checks": dict(self.checks),
        }

    @classmethod
    def from_dict(cls, payload) -> "NonlinearLoadIncrementInfo":
        """Restore one accepted/attempted increment from durable JSON data."""

        if not isinstance(payload, dict):
            raise TypeError("Nonlinear increment records must be mappings.")
        residual = payload.get("residual_norm")
        result = cls(
            increment=int(payload["increment"]),
            attempt=int(payload["attempt"]),
            start_load_factor=float(payload["start_load_factor"]),
            load_factor=float(payload["load_factor"]),
            converged=bool(payload["converged"]),
            iterations=int(payload["iterations"]),
            residual_norm=float("nan") if residual is None else float(residual),
            converged_reason=int(payload["converged_reason"]),
            message=str(payload.get("message", "")),
            checks=dict(payload.get("checks", {})),
        )
        finite_values = (result.start_load_factor, result.load_factor)
        if (
            result.increment <= 0
            or result.attempt <= 0
            or result.iterations < 0
            or not all(np.isfinite(value) for value in finite_values)
            or (residual is not None and not np.isfinite(result.residual_norm))
            or result.load_factor <= result.start_load_factor
        ):
            raise ValueError("Invalid nonlinear increment checkpoint record.")
        return result


@dataclass(frozen=True)
class NonlinearLoadPathInfo:
    """Accepted and attempted increments for an ordinary nonlinear step."""

    increments: tuple[NonlinearLoadIncrementInfo, ...]
    attempts: tuple[NonlinearLoadIncrementInfo, ...]
    incrementation: object
    target_load_factor: float = 1.0

    @property
    def converged(self) -> bool:
        return (
            bool(self.increments)
            and all(item.converged for item in self.increments)
            and abs(self.increments[-1].load_factor - self.target_load_factor)
            <= 1.0e-12
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "nonlinear_load_path",
            "converged": self.converged,
            "accepted_increment_count": len(self.increments),
            "attempt_count": len(self.attempts),
            "target_load_factor": self.target_load_factor,
            "incrementation": self.incrementation.summary(),
            "increments": tuple(item.as_dict() for item in self.increments),
            "attempts": tuple(item.as_dict() for item in self.attempts),
        }


def _increment_call(comm, operation, *args, decision=False, **kwargs):
    """Finish a Python callback on every rank before starting the next phase.

    Preserve the exception on its originating rank, including interruptions.
    A callback that uses collectives must still complete those collectives.
    Decision phases return (increment info, local payload). Synchronize the
    decision with the failure flag, never the field or solver payload.
    """
    if comm.size == 1:
        return operation(*args, **kwargs)
    failure = None
    try:
        value = operation(*args, **kwargs)
        status = 1 if decision and not value[0].converged else 0
    except BaseException as exc:
        failure = exc
        status = 2
    # An exception outranks a numerical rejection, which outranks acceptance.
    outcome = np.array(status, dtype=np.int32)
    comm.Allreduce(MPI.IN_PLACE, outcome, op=MPI.MAX)
    if outcome == 2:
        message = None if failure is None else f"{type(failure).__name__}: {failure}"
        errors = object_allgather(comm, message)
        if failure is not None:
            raise failure
        rank = next(i for i, error in enumerate(errors) if error is not None)
        raise RuntimeError(f"Rank {rank}: nonlinear increment failed: {errors[rank]}")
    if outcome == 1 and status == 0:
        info, _ = value
        return replace(info, converged=False, message="increment rejected on another rank"), None
    return value


def _rollback_increment(comm, cleanup, failure):
    """Try every participant without masking the original failure."""
    error = failure
    for restore, state in cleanup:
        try:
            _increment_call(comm, restore, state)
        except BaseException as exc:
            if error is None:
                error = exc
            else:
                error.add_note(f"Nonlinear increment rollback failed: {exc}")
    if failure is None and error is not None:
        raise error


def _check_converged_field(solution, expected):
    if not np.array_equal(solution.x.array, expected):
        raise RuntimeError("A nonlinear callback changed the converged solution.")


class _IncrementTrial:
    """Rollback an ordinary increment until its accepted boundary is published."""

    def __init__(self, step, recorder):
        self.step = step
        self.comm = step.solution.function_space.mesh.comm
        self.factor = step.accepted_load_factor
        # This array is replaced, never updated in place, at acceptance.
        self.solution = step._accepted_solution_values
        self.next_size = step.next_increment_size
        self.accepted = len(step.accepted_increments)
        self.attempts = len(step.attempted_increments)
        self.snapshots = len(step.snapshots)
        self.checkpoints = list(step.checkpoints)
        self.events = len(step.execution_events)
        # Started + converged can evict old events from the bounded recorder.
        self.trace = list(step.execution_events) if self.events + 2 > recorder.max_events else None
        self.observers = ()
        self.duals = None
        self.loaded = False
        self.committed = False

    def __enter__(self):
        return self

    def load(self, factor):
        self.loaded = True
        _increment_call(self.comm, self.step._update_factor, factor)

    def capture(self, info, solve_info, until):
        step = self.step
        self.observers = _snapshot_accepted_observers(step.accepted_observers, comm=self.comm)
        self.duals = step.constraint_dual_history.snapshot_runtime_state()
        save = step.output_every is not None and (
            info.increment % step.output_every == 0 or abs(info.load_factor - until) <= 1.e-12
        )
        try:
            station = _accepted_station(
                step, step.solution, info.increment, info.load_factor, solve_info, save,
            )
            for observer in step.accepted_observers:
                _increment_call(self.comm, observer.accept, station)
            if step.constraint_assets:
                _increment_call(self.comm, step._capture_constraint_duals, info.load_factor)
        except Exception as exc:
            # Existing evidence rejection policy. Never cut back a failed
            # savepoint, load setter, acceptance callback or checkpoint.
            return replace(
                info, converged=False,
                message=f"accepted-boundary evidence capture failed: {type(exc).__name__}: {exc}",
            ), None
        return info, station if save else None

    def publish(self, info, snapshot, control, emit, candidate):
        step = self.step
        step.accepted_increments.append(info)
        step.accepted_load_factor = info.load_factor
        if snapshot is not None:
            step.snapshots.append(snapshot)
        emit(
            SolveEvent(
                "increment_converged", step.name,
                increment=info.increment, attempt=info.attempt,
                start_factor=info.start_load_factor, target_factor=info.load_factor,
                iteration=info.iterations, residual_norm=info.residual_norm,
            ),
            expected=candidate,
        )
        step.next_increment_size = (
            control.after_convergence(info.load_factor - info.start_load_factor, info.iterations)
            if control.automatic else None
        )
        step._accepted_solution_values = candidate
        _increment_call(self.comm, step._save_scheduled_checkpoint)
        self.committed = True

    def __exit__(self, kind, failure, traceback):
        if failure is None and self.committed:
            return
        step = self.step
        if failure is not None:
            # An interrupted trial is not a rejected numerical attempt.
            del step.attempted_increments[self.attempts:]
            if self.trace is None:
                del step.execution_events[self.events:]
            else:
                step.execution_events[:] = self.trace
        del step.accepted_increments[self.accepted:]
        del step.snapshots[self.snapshots:]
        step.checkpoints[:] = self.checkpoints
        step.accepted_load_factor = self.factor
        step.next_increment_size = self.next_size
        step._accepted_solution_values = self.solution
        step.solution.x.array[:] = self.solution
        step.solution.x.scatter_forward()
        cleanup = []
        if self.duals is not None:
            cleanup.append((step.constraint_dual_history.restore_runtime_state, self.duals))
        cleanup.extend((observer.restore_runtime_state, state) for observer, state in self.observers)
        if self.loaded:
            cleanup.append((step._update_factor, self.factor))
        _rollback_increment(self.comm, cleanup, failure)


@dataclass
class IncrementalNonlinearVariationalProblem:
    """Ordinary nonlinear equilibrium with automatic load incrementation.

    Unlike :class:`AffineNonlinearVariationalProblem`, this path uses standard
    Dirichlet constraints. Natural loads and prescribed end-of-step values are
    driven by one normalized factor. Failed attempts restore the accepted
    field and boundary state before cutback.
    """

    residual_form: object
    solution: object
    factor: object
    value_path: object
    update_load: object | None = None
    acceptance_check: object | None = None
    bcs: list = field(default_factory=list)
    constraint_assets: tuple[object, ...] = ()
    jacobian_form: object | None = None
    incrementation: object | None = None
    solver_options: NonlinearSolverOptions | NewtonSolverOptions | None = None
    output_every: int | None = 1
    progress: object = True
    status_file: object | None = None
    name: str = "incremental_nonlinear"
    petsc_options_prefix: str = "agentfem_incremental_nonlinear_"
    procedure: object | None = None
    result_field_factory: object | None = None
    result_field_recovery: object | None = None
    result_field_role: str = "primary_subfield"
    snapshot_field_factory: object | None = None
    checkpoint_policy: object | None = None
    checkpoint_identity: object | None = None
    accepted_observers: tuple[object, ...] = ()
    _attempt_solver: object | None = field(default=None, repr=False)
    _attempt_backend: str = field(default="assembled_ufl", repr=False)
    last_solve_info: NonlinearLoadPathInfo | None = field(default=None, init=False)
    snapshots: list = field(default_factory=list, init=False)
    execution_events: list = field(default_factory=list, init=False)
    checkpoints: list = field(default_factory=list, init=False)
    accepted_history_recorders: dict[str, object] = field(
        default_factory=dict,
        init=False,
    )
    accepted_load_factor: float = field(default=0.0, init=False)
    accepted_increments: list[NonlinearLoadIncrementInfo] = field(
        default_factory=list, init=False
    )
    attempted_increments: list[NonlinearLoadIncrementInfo] = field(
        default_factory=list, init=False
    )
    next_increment_size: float | None = field(default=None, init=False)
    constraint_dual_history: ConstraintDualHistory = field(
        default_factory=ConstraintDualHistory, init=False
    )
    _constraint_dual_state: str | None = field(default=None, init=False, repr=False)
    _accepted_solution_values: np.ndarray | None = field(
        default=None, init=False, repr=False
    )

    def checkpoint_capabilities(self) -> checkpointing.CheckpointCapabilities:
        """Declare the accepted-boundary restart contract."""

        return checkpointing.CheckpointCapabilities(
            schemas=("agentfem.incremental-nonlinear-checkpoint.v1",),
            boundary="accepted_increment",
            payload_scope="full_restart_state",
            state_components=(
                "accepted solution",
                "load-path ledger",
                "constraint dual history",
                "named accepted-observer state",
                "solver continuation controls",
            ),
            atomic_publication=True,
            rank_count_portability="supported",
            identity_scope=(
                "mesh and function space",
                "loads and constraints",
                "solution controls",
                "accepted-observer registry",
            ),
            limitations=(
                "every accepted observer must be named and restartable",
            ),
            evidence=("MPI 1-to-2 and 2-to-1 portable restart",),
        )

    def _capture_constraint_duals(self, load_factor: float) -> None:
        if not self.constraint_assets:
            return
        from .constraints import collect_provider_duals

        self._constraint_dual_state = "accepted"
        try:
            evidence = collect_provider_duals(self.constraint_assets, self)
        finally:
            self._constraint_dual_state = None
        if evidence:
            self.constraint_dual_history.append(load_factor, evidence)

    def solve(self, *, until: float = 1.0):
        """Advance to one accepted load factor without discarding prior history."""

        options = self.solver_options if self._attempt_solver is None else None
        with _variational_sequence(options) as (solver, discard):
            return self._advance(until, solver or solve_nonlinear_problem, discard)

    def _solve_trial(self, solve_attempt, options, increment, attempt, factor):
        """Classify only equilibrium failures and explicit physical rejections."""
        from dolfinx import has_petsc

        solve_errors = (RuntimeError, ValueError)
        if has_petsc:
            from petsc4py import PETSc
            solve_errors += (PETSc.Error,)
        result = None
        message = ""
        try:
            if self._attempt_solver is None:
                _, result = solve_attempt(
                    self.residual_form, self.solution,
                    bcs=self.bcs, jacobian_form=self.jacobian_form, options=options,
                    petsc_options_prefix=f"{self.petsc_options_prefix}{increment}_{attempt}_",
                )
            else:
                _, result = self._attempt_solver()
            converged = result.converged and bool(np.all(np.isfinite(self.solution.x.array)))
        except solve_errors as exc:
            if isinstance(exc, NotImplementedError) or getattr(exc, "agentfem_code", None) in {
                "AFM-FORM-UNSUPPORTED", "AFM-CUDA-UNAVAILABLE",
            }:
                raise
            converged = False
            message = f"{type(exc).__name__}: {exc}"

        info = NonlinearLoadIncrementInfo(
            increment=increment, attempt=attempt,
            start_load_factor=self.accepted_load_factor, load_factor=factor,
            converged=converged, message=message,
            iterations=0 if result is None else result.iterations,
            residual_norm=float("nan") if result is None else result.function_norm,
            converged_reason=0 if result is None else getattr(result, "converged_reason", 0),
        )
        return info, result

    def _check_trial(self, info, result):
        checks = dict(self.acceptance_check())
        accepted = bool(checks.get("accepted", True))
        message = "" if accepted else str(checks.get("message", "increment failed its physical acceptance check"))
        return replace(
            info, checks=checks, converged=accepted, message=message,
        ), result

    @staticmethod
    def _retry_size(control, rejected):
        """An exhausted attempt is terminal, not an interrupted pending retry."""
        size = control.after_failure(rejected.load_factor - rejected.start_load_factor)
        if rejected.attempt > control.max_cutbacks or size < control.minimum - 1.e-15:
            return None
        return max(control.minimum, size)

    def _advance(self, until, solve_attempt, discard):
        from . import steps as step_controls
        from .diagnostics import (
            SolveEventRecorder,
            StandardRunReporter,
            comm_of,
            compose_reporters,
        )

        if self.checkpoint_policy is not None:
            checkpointing.validate_policy(self, self.checkpoint_policy)
        selected_until = float(until)
        if not np.isfinite(selected_until) or not 0.0 < selected_until <= 1.0:
            raise ValueError(
                "Incremental nonlinear solve until must be finite and in (0, 1]."
            )
        if selected_until <= self.accepted_load_factor + 1.0e-12:
            raise ValueError(
                "Incremental nonlinear solve until must exceed the currently "
                "accepted load factor."
            )
        if self.output_every is not None and self.output_every <= 0:
            raise ValueError("Incremental nonlinear output_every must be positive.")
        if self._attempt_solver is not None and not callable(self._attempt_solver):
            raise TypeError("_attempt_solver must be callable when provided.")
        control = step_controls.normalize(self.incrementation)
        selected_options = self.solver_options or NewtonSolverOptions()
        attempt_options = replace(_variational_options(selected_options), error_if_not_converged=False)
        if isinstance(control, step_controls.FixedIncrementation) and not any(
            abs(selected_until - factor) <= 1.0e-12 for factor in control.load_factors
        ):
            raise ValueError(
                "A partial fixed-increment solve must stop at a prescribed load factor."
            )
        # An interruption between a cutback and its acceptance must not
        # replay the rejected load or reset the configured retry budget.
        cutbacks = 0
        if control.automatic and self.attempted_increments and self.next_increment_size is not None:
            last = self.attempted_increments[-1]
            if not last.converged and self._retry_size(control, last) == self.next_increment_size:
                cutbacks = last.attempt
        fresh = self.accepted_load_factor <= 1.0e-12 and not self.accepted_increments and not cutbacks
        recorder = SolveEventRecorder(self.execution_events)
        if fresh:
            recorder.clear()
        if self.progress is True:
            reporter = compose_reporters(
                recorder,
                StandardRunReporter(
                    comm_of(self.solution),
                    status_file=self.status_file,
                    show_iterations=False,
                ),
            )
        elif self.progress in (False, None):
            reporter = recorder
        else:
            reporter = compose_reporters(recorder, self.progress)

        comm = self.solution.function_space.mesh.comm

        def report(event, expected):
            reporter.emit(event)
            if expected is not None:
                _check_converged_field(self.solution, expected)

        def emit(event, *, expected=None) -> None:
            _increment_call(comm, report, event, expected)

        if fresh:
            self.snapshots.clear()
            self.accepted_load_factor = 0.0
            self.accepted_increments.clear()
            self.attempted_increments.clear()
            self.constraint_dual_history.clear()
            self.next_increment_size = None
            self._accepted_solution_values = self.solution.x.array.copy()
        elif self._accepted_solution_values is None:
            self._accepted_solution_values = self.solution.x.array.copy()
        else:
            self._require_accepted_field(
                "Incremental nonlinear continuation requires the current field "
                "to equal the last accepted state."
            )
        snapshots_before_observer_initialization = list(self.snapshots)
        if (
            not self.snapshots
            or abs(
                self.snapshots[-1].load_factor - self.accepted_load_factor
            )
            > 1.0e-12
        ):
            initial_snapshot = _load_snapshot(
                len(self.accepted_increments),
                self.accepted_load_factor,
                self.solution,
                field_factory=self.snapshot_field_factory,
            )
            self.snapshots.append(initial_snapshot)
        else:
            initial_snapshot = self.snapshots[-1]
        initial_observer_state = _snapshot_accepted_observers(
            self.accepted_observers,
            comm=self.solution.function_space.mesh.comm,
        )
        try:
            for observer in self.accepted_observers:
                if not fresh and hasattr(observer, "prepare_resume"):
                    _increment_call(comm, observer.prepare_resume, initial_snapshot)
                else:
                    _increment_call(comm, observer.reset, initial_snapshot)
        except BaseException:
            _restore_accepted_observers(initial_observer_state)
            self.snapshots[:] = snapshots_before_observer_initialization
            raise
        history = self.accepted_increments
        attempts = self.attempted_increments
        accepted_factor = float(self.accepted_load_factor)
        total_attempts = 0
        proposed_size = (
            self.next_increment_size or control.initial
            if isinstance(control, step_controls.AutomaticIncrementation)
            else 0.0
        )
        _increment_call(comm, self._update_factor, accepted_factor)
        if fresh:
            self._capture_constraint_duals(0.0)
        emit(
            SolveEvent(
                "step_started" if fresh else "step_resumed",
                self.name,
                incrementation=control.summary()["kind"],
                start_factor=accepted_factor,
                target_factor=selected_until,
            )
        )

        while accepted_factor < selected_until - 1.0e-12:
            increment_number = len(history) + 1
            if isinstance(control, step_controls.AutomaticIncrementation):
                if len(history) >= control.max_increments:
                    self._fail(
                        history,
                        attempts,
                        control,
                        emit,
                        increment_number,
                        total_attempts,
                        accepted_factor,
                        "maximum accepted increments reached before the requested "
                        "load factor",
                        target_load_factor=selected_until,
                    )
                factor = min(selected_until, accepted_factor + proposed_size)
            else:
                factor = control.load_factors[len(history)]
            attempt_number = cutbacks + 1
            total_attempts += 1
            with _IncrementTrial(self, recorder) as trial:
                emit(
                    SolveEvent(
                        "increment_started", self.name,
                        increment=increment_number, attempt=attempt_number,
                        start_factor=accepted_factor, target_factor=factor,
                    )
                )
                trial.load(factor)
                info, solve_info = _increment_call(
                    comm, self._solve_trial, solve_attempt, attempt_options,
                    increment_number, attempt_number, factor, decision=True,
                )
                if info.converged:
                    # Freeze the equilibrium before any acceptance/observer callbacks.
                    # This same copy becomes the next rollback point on publication.
                    candidate = self.solution.x.array.copy()
                if info.converged and self.acceptance_check is not None:
                    info, solve_info = _increment_call(
                        comm, self._check_trial, info, solve_info, decision=True,
                    )
                if info.converged:
                    info, snapshot = _increment_call(
                        comm, trial.capture, info, solve_info, selected_until, decision=True,
                    )
                attempts.append(info)
                if info.converged:
                    trial.publish(info, snapshot, control, emit, candidate)
                    proposed_size = self.next_increment_size
                    accepted_factor = factor
                    cutbacks = 0
                    continue

            if discard is not None:
                discard()
            if isinstance(control, step_controls.FixedIncrementation):
                self._fail(
                    history,
                    attempts,
                    control,
                    emit,
                    increment_number,
                    total_attempts,
                    factor,
                    f"fixed increment failed at load factor {factor:.6g}",
                    info=info,
                    target_load_factor=selected_until,
                )
            cutbacks = info.attempt
            next_size = self._retry_size(control, info)
            if next_size is None:
                self._fail(
                    history,
                    attempts,
                    control,
                    emit,
                    increment_number,
                    total_attempts,
                    factor,
                    "automatic increment exhausted its cutback policy",
                    info=info,
                    target_load_factor=selected_until,
                )
            proposed_size = next_size
            self.next_increment_size = proposed_size
            emit(
                SolveEvent(
                    "increment_cutback",
                    self.name,
                    increment=increment_number,
                    attempt=attempt_number,
                    start_factor=accepted_factor,
                    target_factor=factor,
                    iteration=info.iterations,
                    residual_norm=info.residual_norm,
                    next_increment=proposed_size,
                )
            )

        self.last_solve_info = NonlinearLoadPathInfo(
            tuple(history), tuple(attempts), control, selected_until
        )
        emit(
            SolveEvent(
                "step_completed",
                self.name,
                increment=len(history),
                attempt=total_attempts,
                target_factor=selected_until,
            )
        )
        return self.solution

    def _checkpoint_scientific_identity(self) -> dict[str, object]:
        """Return the partition-independent identity of the resumable path."""

        from .checkpointing import function_portable_identity
        from .input_effects import summary_of

        solution_identity = function_portable_identity(self.solution)
        update_identity = summary_of(self.update_load)
        if not bool(update_identity["restart_identity_bound"]):
            raise ValueError(
                "Incremental nonlinear checkpointing requires an explicit "
                "identity for every time/load update callback."
            )
        supplied = self.checkpoint_identity
        if supplied is None:
            supplied = {
                "constraints": tuple(
                    _describe_asset(item) for item in self.constraint_assets
                ),
            }
        return {
            "procedure": (
                self.procedure.summary()
                if hasattr(self.procedure, "summary")
                else self.procedure
            ),
            "incrementation": self.incrementation.summary(),
            "solver_options": (
                self.solver_options.summary()
                if hasattr(self.solver_options, "summary")
                else self.solver_options
            ),
            "solution": solution_identity,
            "value_path": (
                self.value_path.summary()
                if hasattr(self.value_path, "summary")
                else type(self.value_path).__name__
            ),
            "time_inputs": update_identity,
            "scientific_inputs": supplied,
            "accepted_history_recorders": {
                name: {"kind": type(recorder).__name__}
                for name, recorder in sorted(self.accepted_history_recorders.items())
            },
        }

    def _validated_checkpoint_recorders(self) -> dict[str, object]:
        """Return the complete named, restartable accepted-observer registry."""

        named = dict(self.accepted_history_recorders)
        unnamed = [
            type(observer).__name__
            for observer in self.accepted_observers
            if not any(observer is recorder for recorder in named.values())
        ]
        missing_methods = {
            name: tuple(
                method
                for method in (
                    "snapshot_runtime_state",
                    "restore_runtime_state",
                    "checkpoint_state",
                    "restore_checkpoint_state",
                )
                if not callable(getattr(recorder, method, None))
            )
            for name, recorder in named.items()
        }
        missing_methods = {
            name: methods for name, methods in missing_methods.items() if methods
        }
        if unnamed or missing_methods:
            details = []
            if unnamed:
                details.append(f"unnamed observers={tuple(unnamed)}")
            if missing_methods:
                details.append(f"nonrestartable recorders={missing_methods}")
            raise TypeError(
                "Incremental nonlinear checkpointing requires every accepted "
                "observer to be named and restartable; " + "; ".join(details) + "."
            )
        return named

    def _checkpoint_context(self, comm):
        # A rank-local identity mismatch must not leave peers entering the
        # next collective. The identity includes recorder names and types.
        def prepare():
            identity = self._checkpoint_scientific_identity()
            named = self._validated_checkpoint_recorders()
            return identity, dict(sorted(named.items())), checkpointing._json_fingerprint(identity)

        identity, recorders, digest = _increment_call(comm, prepare)
        if comm.size > 1 and any(other != digest for other in object_allgather(comm, digest)):
            raise ValueError("Incremental nonlinear checkpoint identity differs across ranks.")
        return identity, recorders

    @staticmethod
    def _validate_checkpoint_history(accepted, attempted, coordinate, next_size):
        """Only a completed increment, never a pending retry, is restartable."""
        if (
            not accepted
            or abs(accepted[-1].load_factor - coordinate) > 1.0e-12
            or not 0.0 < coordinate <= 1.0
        ):
            raise ValueError(
                "Incremental nonlinear checkpoint coordinate and accepted history disagree."
            )
        previous_factor = 0.0
        for index, item in enumerate(accepted, start=1):
            if (
                item.increment != index
                or not item.converged
                or abs(item.start_load_factor - previous_factor) > 1.0e-12
            ):
                raise ValueError(
                    "Incremental nonlinear checkpoint accepted history is "
                    "not a contiguous converged path."
                )
            previous_factor = item.load_factor
        if (
            not attempted
            or attempted[-1].as_dict() != accepted[-1].as_dict()
            or any(not 1 <= item.increment <= len(accepted) for item in attempted)
        ):
            raise ValueError(
                "Incremental nonlinear checkpoint attempted and accepted histories disagree."
            )
        if next_size is not None and (not np.isfinite(next_size) or next_size <= 0.0):
            raise ValueError("Invalid next increment size in checkpoint.")

    @staticmethod
    def _checkpoint_manifest_path(path) -> Path:
        selected = Path(path)
        if selected.name.endswith(".checkpoint.json"):
            return selected
        if selected.suffix:
            selected = selected.with_suffix("")
        return selected.with_name(selected.name + ".checkpoint.json")

    def _save_scheduled_checkpoint(self) -> None:
        policy = self.checkpoint_policy
        if policy is None:
            return
        increment = len(self.accepted_increments)
        due = increment % int(policy.every) == 0
        due = due or (bool(policy.final) and self.accepted_load_factor >= 1.0 - 1.0e-12)
        if not due:
            return
        self.save_checkpoint(
            policy.path(step_name=self.name, increment=increment),
            portable=bool(policy.portable),
        )
        _prune_nonlinear_checkpoints(self)

    def _require_accepted_field(self, message):
        # No rank may enter observer/checkpoint collectives if a peer cannot resume.
        comm = self.solution.function_space.mesh.comm
        error = None
        if self._accepted_solution_values is None:
            error = "No accepted nonlinear state is available."
        elif not np.allclose(self.solution.x.array, self._accepted_solution_values,
                             rtol=0.0, atol=1.0e-12):
            error = message
        for rank, reason in enumerate(object_allgather(comm, error)):
            if reason is not None:
                raise RuntimeError(f"Rank {rank}: {reason}")

    def save_checkpoint(self, path, *, portable: bool | None = None) -> Path:
        """Save one fully accepted ordinary nonlinear boundary atomically."""

        del portable  # Ordinary nonlinear checkpoints are always portable.
        from .checkpointing import atomic_write_text, save_portable_state_bundle
        from .results import CheckpointRecord

        comm = self.solution.function_space.mesh.comm
        self._require_accepted_field(
            "Checkpointing is permitted only at a fully accepted nonlinear boundary."
        )
        _increment_call(
            comm, self._validate_checkpoint_history, self.accepted_increments,
            self.attempted_increments, self.accepted_load_factor, self.next_increment_size,
        )
        identity, recorders = self._checkpoint_context(comm)
        duals = _increment_call(comm, self.constraint_dual_history.checkpoint_state)
        observer_state = {
            name: _increment_call(comm, recorder.checkpoint_state)
            for name, recorder in recorders.items()
        }
        if recorders:
            _increment_call(comm, _check_converged_field, self.solution, self._accepted_solution_values)
        manifest = self._checkpoint_manifest_path(path)
        bundle = save_portable_state_bundle(manifest, state={"U": self.solution})
        payload = {
            "schema": "agentfem.incremental-nonlinear-checkpoint.v1",
            "identity": identity,
            "coordinate_name": "load_factor",
            "coordinate": self.accepted_load_factor,
            "writer_rank_count": int(comm.size),
            "portable": True,
            "nodal_state": bundle["record"],
            "nodal_identity": bundle["identities"],
            "accepted_increments": [
                item.as_dict() for item in self.accepted_increments
            ],
            "attempted_increments": [
                item.as_dict() for item in self.attempted_increments
            ],
            "next_increment_size": self.next_increment_size,
            "execution_events": [
                item.as_dict() if hasattr(item, "as_dict") else dict(item)
                for item in self.execution_events
            ],
            "constraint_dual_history": duals,
            "accepted_observer_state": observer_state,
        }
        error = None
        if comm.rank == 0:
            try:
                atomic_write_text(
                    manifest,
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                )
            except Exception as exc:  # pragma: no cover - filesystem failure
                error = f"{type(exc).__name__}: {exc}"
        error = comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(
                f"Incremental nonlinear checkpoint manifest write failed: {error}"
            )
        comm.barrier()
        record = CheckpointRecord(
            name=f"{self.name}_increment_{len(self.accepted_increments)}",
            path=manifest,
            schema=payload["schema"],
            step_name=self.name,
            coordinate_name="load_factor",
            coordinate_value=self.accepted_load_factor,
            portable=True,
            metadata={
                "accepted_increment_count": len(self.accepted_increments),
                "writer_rank_count": int(comm.size),
                "role": "accepted_state",
            },
        )
        self.checkpoints[:] = [
            item for item in self.checkpoints if item.path != manifest
        ]
        self.checkpoints.append(record)
        return manifest

    def load_checkpoint(self, path) -> None:
        """Atomically restore solution, path ledger, events, and dual history."""

        from .checkpointing import (
            load_portable_state_bundle,
            validate_checkpoint_record,
        )
        from .results import CheckpointRecord

        manifest = self._checkpoint_manifest_path(path)
        comm = self.solution.function_space.mesh.comm
        current_identity, recorders = self._checkpoint_context(comm)
        envelope = None
        if comm.rank == 0:
            try:
                envelope = {
                    "payload": json.loads(manifest.read_text(encoding="utf-8")),
                    "error": None,
                }
            except Exception as exc:
                envelope = {
                    "payload": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        envelope = comm.bcast(envelope, root=0)
        if envelope["error"] is not None:
            raise RuntimeError(
                "Incremental nonlinear checkpoint manifest read failed: "
                f"{envelope['error']}"
            )
        payload = envelope["payload"]
        if payload.get("schema") != "agentfem.incremental-nonlinear-checkpoint.v1":
            raise ValueError("Unsupported incremental nonlinear checkpoint schema.")
        current_identity = json.loads(json.dumps(current_identity, sort_keys=True))
        if payload.get("identity") != current_identity:
            stored_identity = payload.get("identity")
            differing = tuple(
                sorted(
                    key
                    for key in set(current_identity)
                    | set(stored_identity if isinstance(stored_identity, dict) else {})
                    if not isinstance(stored_identity, dict)
                    or current_identity.get(key) != stored_identity.get(key)
                )
            )
            raise ValueError(
                "Incremental nonlinear checkpoint mesh/function space, loads, "
                "constraints, or solution controls differ from this analysis; "
                f"identity sections={differing}."
            )
        validation_error = None
        if comm.rank == 0:
            try:
                validate_checkpoint_record(manifest.parent, payload["nodal_state"])
            except Exception as exc:
                validation_error = f"{type(exc).__name__}: {exc}"
        validation_error = comm.bcast(validation_error, root=0)
        if validation_error is not None:
            raise RuntimeError(
                "Incremental nonlinear checkpoint payload validation failed: "
                f"{validation_error}"
            )

        accepted = [
            NonlinearLoadIncrementInfo.from_dict(item)
            for item in payload["accepted_increments"]
        ]
        attempted = [
            NonlinearLoadIncrementInfo.from_dict(item)
            for item in payload["attempted_increments"]
        ]
        coordinate = float(payload["coordinate"])
        next_size = payload.get("next_increment_size")
        next_size = None if next_size is None else float(next_size)
        self._validate_checkpoint_history(accepted, attempted, coordinate, next_size)
        observer_state = payload.get("accepted_observer_state", {})
        if set(observer_state) != set(recorders):
            raise ValueError(
                "Incremental nonlinear checkpoint observer history differs "
                "from the current output lifecycle."
            )

        backup = {
            "solution": self.solution.x.array.copy(),
            "accepted_solution": (
                None
                if self._accepted_solution_values is None
                else self._accepted_solution_values.copy()
            ),
            "accepted_load_factor": self.accepted_load_factor,
            "accepted_increments": list(self.accepted_increments),
            "attempted_increments": list(self.attempted_increments),
            "next_increment_size": self.next_increment_size,
            "execution_events": list(self.execution_events),
            "last_solve_info": self.last_solve_info,
            "snapshots": list(self.snapshots),
            "checkpoints": list(self.checkpoints),
            "constraint_dual_history": (
                _increment_call(comm, self.constraint_dual_history.snapshot_runtime_state)
            ),
            "accepted_observers": {
                name: _increment_call(comm, recorder.snapshot_runtime_state)
                for name, recorder in recorders.items()
            },
        }
        try:
            load_portable_state_bundle(
                manifest,
                state={"U": self.solution},
                record=payload["nodal_state"],
                identities=payload["nodal_identity"],
            )
            self.accepted_increments[:] = accepted
            self.attempted_increments[:] = attempted
            self.accepted_load_factor = coordinate
            self.next_increment_size = next_size
            self.execution_events[:] = [
                SolveEvent.from_dict(item)
                for item in payload.get("execution_events", ())
            ]
            self.constraint_dual_history.restore_checkpoint_state(
                payload.get("constraint_dual_history"),
                accepted_factor=coordinate,
            )
            if (
                self.constraint_dual_history.records
                and abs(
                    self.constraint_dual_history.records[0]["load_factor"]
                )
                > 1.0e-12
            ):
                raise ValueError(
                    "Constraint dual checkpoint history must begin at load factor zero."
                )
            self._accepted_solution_values = self.solution.x.array.copy()
            _increment_call(comm, self._update_factor, coordinate)
            current_snapshot = _load_snapshot(
                len(accepted),
                coordinate,
                self.solution,
                solve_info=accepted[-1],
                field_factory=self.snapshot_field_factory,
            )
            for name, recorder in recorders.items():
                _increment_call(
                    comm, recorder.restore_checkpoint_state, observer_state[name],
                    current_snapshot=current_snapshot,
                )
            _increment_call(comm, _check_converged_field, self.solution, self._accepted_solution_values)
            self.last_solve_info = NonlinearLoadPathInfo(
                tuple(accepted), tuple(attempted), self.incrementation, coordinate
            )
            self.snapshots[:] = [current_snapshot]
        except BaseException as failure:
            self.solution.x.array[:] = backup["solution"]
            self.solution.x.scatter_forward()
            self._accepted_solution_values = backup["accepted_solution"]
            self.accepted_load_factor = backup["accepted_load_factor"]
            self.accepted_increments[:] = backup["accepted_increments"]
            self.attempted_increments[:] = backup["attempted_increments"]
            self.next_increment_size = backup["next_increment_size"]
            self.execution_events[:] = backup["execution_events"]
            self.last_solve_info = backup["last_solve_info"]
            self.snapshots[:] = backup["snapshots"]
            self.checkpoints[:] = backup["checkpoints"]
            cleanup = [
                (self.constraint_dual_history.restore_runtime_state, backup["constraint_dual_history"])
            ]
            cleanup.extend(
                (recorders[name].restore_runtime_state, state)
                for name, state in backup["accepted_observers"].items()
            )
            cleanup.append((self._update_factor, self.accepted_load_factor))
            _rollback_increment(comm, cleanup, failure)
            raise
        self.checkpoints.append(
            CheckpointRecord(
                name=f"{self.name}_restart_{len(self.accepted_increments)}",
                path=manifest,
                schema=payload["schema"],
                step_name=self.name,
                coordinate_name="load_factor",
                coordinate_value=self.accepted_load_factor,
                portable=True,
                metadata={
                    "writer_rank_count": payload.get("writer_rank_count"),
                    "reader_rank_count": int(comm.size),
                    "restart_mode": "portable_coordinate_keyed_state",
                    "role": "restart_source",
                },
            )
        )

    def _update_factor(self, factor: float) -> None:
        self.factor.value = default_scalar_type(factor)
        self.value_path.update(factor)
        if self.update_load is not None:
            self.update_load(float(factor))

    def _fail(
        self,
        history,
        attempts,
        control,
        emit,
        increment,
        total_attempts,
        factor,
        message,
        *,
        info=None,
        target_load_factor=1.0,
    ) -> None:
        self.last_solve_info = NonlinearLoadPathInfo(
            tuple(history), tuple(attempts), control, target_load_factor
        )
        emit(
            SolveEvent(
                "step_failed",
                self.name,
                increment=increment,
                attempt=total_attempts,
                target_factor=factor,
                iteration=0 if info is None else info.iterations,
                residual_norm=None if info is None else info.residual_norm,
                message=message,
            )
        )
        raise RuntimeError(message)

    def solve_result(
        self,
        *,
        output=None,
        fields=(),
        strict_output: bool = False,
        metadata=None,
    ):
        """Solve and complete one model-owned nonlinear result lifecycle."""

        from .results._nonlinear_step import from_incremental_nonlinear_step
        from .results.performance import attach_performance

        started = perf_counter()
        solution = (
            self.solution
            if self.accepted_load_factor >= 1.0 - 1.0e-12
            else self.solve()
        )
        solve_seconds = perf_counter() - started
        result_started = perf_counter()
        result = from_incremental_nonlinear_step(
            self,
            solution,
            output=output,
            fields=fields,
            strict_output=strict_output,
            metadata=metadata,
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

    def reaction_field(self, *, name: str = "RF"):
        return _reaction_field(self.residual_form, self.solution, name=name)

    def summary(self) -> dict[str, object]:
        from .input_effects import summary_of

        time_inputs = summary_of(self.update_load)
        summary = {
            "kind": "incremental_nonlinear_variational_problem",
            "name": self.name,
            "num_bcs": len(self.bcs),
            "constraints": tuple(
                _describe_asset(item) for item in self.constraint_assets
            ),
            "incrementation": (
                None if self.incrementation is None else self.incrementation.summary()
            ),
            "snapshot_count": len(self.snapshots),
            "accepted_load_factor": self.accepted_load_factor,
            "accepted_increment_count": len(self.accepted_increments),
            "attempted_increment_count": len(self.attempted_increments),
            "next_increment_size": self.next_increment_size,
            "constraint_dual_sample_count": len(self.constraint_dual_history.records),
            "checkpoint_policy": (
                None
                if self.checkpoint_policy is None
                else self.checkpoint_policy.summary()
            ),
            "checkpoint_capabilities": self.checkpoint_capabilities().summary(
                policy=self.checkpoint_policy
            ),
            "checkpoint_count": len(self.checkpoints),
            "accepted_history_recorders": {
                name: recorder.summary()
                for name, recorder in sorted(self.accepted_history_recorders.items())
                if hasattr(recorder, "summary")
            },
            "primary_result_fields": (
                None
                if self.result_field_factory is None
                else tuple(self.primary_fields)
                if hasattr(self, "primary_fields")
                else "generated"
            ),
            "result_field_recovery": (
                "provider" if self.result_field_recovery is not None else "default"
            ),
            "result_field_role": self.result_field_role,
            "attempt_backend": self._attempt_backend,
            "time_inputs": time_inputs,
            "operator_lifecycle": {
                "kind": "incremental_nonlinear_operator_lifecycle",
                "time_inputs": time_inputs,
                "operator_policy": "assemble_residual_and_tangent_each_attempt",
                "prepared_operator_reused": False,
                "rollback_policy": "restore_accepted_load_coordinate",
            },
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
            "procedure": (None if self.procedure is None else self.procedure.summary()),
        }
        if hasattr(self, "result_field_manifest"):
            summary["result_field_manifest"] = tuple(self.result_field_manifest)
        return summary


@dataclass
class AffineNonlinearVariationalProblem:
    """Nonlinear equilibrium under an exact affine dof reduction."""

    residual_form: object
    jacobian_form: object
    solution: object
    constraint: object
    load_factors: tuple[float, ...] | None = None
    incrementation: object | None = None
    solver_options: AffineNewtonOptions | NewtonSolverOptions | None = None
    output_every: int | None = 1
    output_factors: tuple[float, ...] = ()
    progress: object = True
    status_file: object | None = None
    step_number: int = 1
    name: str = "affine_nonlinear_problem"
    procedure: object | None = None
    result_field_factory: object | None = None
    result_field_recovery: object | None = None
    result_field_role: str = "primary_subfield"
    snapshot_field_factory: object | None = None
    state_transaction: object | None = None
    full_space_operators: tuple[object, ...] = ()
    checkpoint_policy: object | None = None
    acceptance_check: object | None = None
    inelastic_increment_measure: str | None = None
    accepted_observers: tuple[object, ...] = ()
    _equilibrium_procedure: object | None = field(default=None, init=False, repr=False)
    last_solve_info: object | None = field(default=None, init=False)
    snapshots: list = field(default_factory=list, init=False)
    accepted_history_recorders: dict[str, object] = field(
        default_factory=dict,
        init=False,
    )
    execution_events: list[object] = field(default_factory=list, init=False)
    checkpoints: list[object] = field(default_factory=list, init=False)
    accepted_load_factor: float = field(default=0.0, init=False)
    accepted_increments: list[object] = field(default_factory=list, init=False)
    attempted_increments: list[object] = field(default_factory=list, init=False)
    next_increment_size: float | None = field(default=None, init=False)
    constraint_dual_history: AffineConstraintDualHistory = field(
        default_factory=AffineConstraintDualHistory,
        init=False,
    )
    operator_dual_history: ConstraintDualHistory = field(
        default_factory=ConstraintDualHistory,
        init=False,
    )

    def _operator_runtime_state(self) -> tuple[object, ...]:
        """Capture accepted Operator State without serializing a Newton trial."""

        states = []
        for operator in self.full_space_operators:
            snapshot = getattr(operator, "snapshot_runtime_state", None)
            restore = getattr(operator, "restore_runtime_state", None)
            commit = getattr(operator, "commit_accepted", None)
            if callable(snapshot) != callable(restore) or (
                callable(commit) and not callable(snapshot)
            ):
                raise TypeError(
                    "Accepted affine Operator State requires paired runtime "
                    "snapshot/restore methods before a commit method can run."
                )
            states.append(snapshot() if callable(snapshot) else None)
        return tuple(states)

    def _restore_operator_runtime_state(self, states: tuple[object, ...]) -> None:
        if len(states) != len(self.full_space_operators):
            raise ValueError("Affine Operator runtime State count differs.")
        for operator, state in zip(self.full_space_operators, states, strict=True):
            restore = getattr(operator, "restore_runtime_state", None)
            if callable(restore):
                restore(state)
            elif state is not None:
                raise TypeError("Stateful affine Operator has no runtime restore.")

    def _operator_checkpoint_state(self) -> tuple[object, ...]:
        """Obtain only fully accepted, JSON-safe per-Operator State."""

        states = []
        for operator in self.full_space_operators:
            snapshot = getattr(operator, "snapshot_accepted_state", None)
            restore = getattr(operator, "restore_accepted_state", None)
            if callable(snapshot) != callable(restore):
                raise TypeError(
                    "Accepted affine Operator checkpoint State requires paired "
                    "snapshot/restore methods."
                )
            validate = getattr(operator, "validate_accepted_configuration", None)
            if callable(validate):
                validate()
            states.append(snapshot() if callable(snapshot) else None)
        return tuple(states)

    def checkpoint_capabilities(self) -> checkpointing.CheckpointCapabilities:
        """Declare the stateful affine restart contract."""

        prediction = getattr(self.incrementation, "inelastic_prediction_safety", None) is not None
        return checkpointing.CheckpointCapabilities(
            schemas=(
                "agentfem.affine-stateful-checkpoint.v1",
                "agentfem.affine-stateful-checkpoint.v2",
            ),
            boundary="accepted_increment",
            payload_scope="full_restart_state",
            state_components=(
                "accepted nodal state",
                "quadrature material state",
                "load-path ledger",
                "constraint dual history",
                "moving-Operator dual and coordinate history",
                "accepted full-space Operator State when present",
                "accepted-observer state",
            ),
            atomic_publication=True,
            rank_count_portability=(
                "unsupported" if self.full_space_operators or prediction else "supported"
            ),
            identity_scope=(
                "mesh and function space",
                "affine constraint",
                "material and quadrature schema",
                "solver and load-path controls",
                *(
                    ("full-space Operator identities",)
                    if self.full_space_operators else ()
                ),
            ),
            limitations=(("accepted inelastic prediction is serial only",) if prediction else ()) + (
                ("requires a durable state transaction",)
                if not self.full_space_operators else (
                    "requires a durable state transaction",
                    "external full-space Operator composition is serial only",
                )
            ),
            evidence=(("serial accepted-increment prediction restart",) if prediction else (
                ("MPI 1-to-2 and 2-to-1 portable restart",)
                if not self.full_space_operators else ()
            )),
        )

    def assemble_full_residual(self):
        """Return the unconstrained material-plus-Operator residual for duals."""

        from .solvers import _assemble_affine_full_residual

        residual, _ = _assemble_affine_full_residual(
            fem.form(self.residual_form), self.full_space_operators, require_tangent=False,
        )
        return residual

    def _capture_constraint_dual(self, load_factor: float) -> None:
        provider = getattr(self.constraint, "dual_evidence", None)
        if provider is None:
            return
        paired = getattr(self.constraint, "_accepted_dual_evidence_pair", None)
        if callable(paired):
            evidence, outgoing_evidence = paired(self, load_factor=float(load_factor))
        else:
            evidence = provider(self, load_factor=float(load_factor))
            outgoing_evidence = None if evidence is None else provider(
                self, load_factor=float(load_factor), path_side="right",
            )
        if evidence is None:
            return
        self.constraint_dual_history.append(
            load_factor,
            evidence,
            outgoing_evidence=outgoing_evidence,
        )

    def _capture_operator_duals(self, load_factor: float) -> None:
        """Accept provider-owned generalized forces only at committed stations."""

        from .constraints import collect_provider_duals

        moving = tuple(
            operator for operator in self.full_space_operators
            if getattr(operator, "has_prescribed_motion", False)
        )
        if not moving:
            return
        previous = getattr(self, "_constraint_dual_state", None)
        self._constraint_dual_state = "accepted"
        try:
            evidence = collect_provider_duals(moving, self)
        finally:
            self._constraint_dual_state = previous
        if {item.constraint_name for item in evidence} != {
            operator.name for operator in moving
        } or any(item.coordinate is None for item in evidence):
            raise RuntimeError(
                "Moving affine Operators must each publish one named, "
                "work-conjugate force and coordinate at every accepted station."
            )
        self.operator_dual_history.append(load_factor, evidence)

    def solve(self, *, until: float = 1.0):
        """Advance to an accepted load factor without discarding prior history."""

        if self.checkpoint_policy is not None:
            checkpointing.validate_policy(self, self.checkpoint_policy)
        selected_until = float(until)
        if not np.isfinite(selected_until) or not 0.0 < selected_until <= 1.0:
            raise ValueError("Affine solve until must be finite and in (0, 1].")
        if selected_until <= self.accepted_load_factor + 1.0e-12:
            raise ValueError(
                "Affine solve until must exceed the currently accepted load factor."
            )
        if self.output_every is not None and self.output_every <= 0:
            raise ValueError("Affine nonlinear output_every must be positive.")
        # Validate rollback support before initialization or any accepted
        # observer is allowed to mutate its history.
        initial_observer_state = _snapshot_accepted_observers(
            self.accepted_observers,
            comm=self.solution.function_space.mesh.comm,
        )
        initial_snapshots = list(self.snapshots)
        initial_events = list(self.execution_events)
        initial_solution = self.solution.x.array.copy()
        initial_operator_state = self._operator_runtime_state()
        initial_boundary = (
            {
                "accepted_load_factor": self.accepted_load_factor,
                "accepted_increments": list(self.accepted_increments),
                "attempted_increments": list(self.attempted_increments),
                "next_increment_size": self.next_increment_size,
                "checkpoints": list(self.checkpoints),
                "last_solve_info": self.last_solve_info,
                "constraint_dual_history": (
                    self.constraint_dual_history.snapshot_runtime_state()
                ),
                "operator_dual_history": (
                    self.operator_dual_history.snapshot_runtime_state()
                ),
            }
            if self.full_space_operators else None
        )
        initial_transaction_state = (
            None
            if self.state_transaction is None
            else self.state_transaction.snapshot_accepted_boundary()
        )
        self.snapshots.clear()
        fresh = self.accepted_load_factor <= 1.0e-12
        try:
            if fresh:
                self.execution_events.clear()
                self.constraint_dual_history.clear()
                self.operator_dual_history.clear()
                if self.state_transaction is not None and hasattr(
                    self.state_transaction, "initialize"
                ):
                    self.state_transaction.initialize()
            elif self.state_transaction is not None:
                transaction_factor = float(
                    getattr(self.state_transaction, "accepted_factor", -1.0)
                )
                if abs(transaction_factor - self.accepted_load_factor) > 1.0e-12:
                    raise RuntimeError(
                        "Affine problem and material transaction disagree on the "
                        "accepted load factor."
                    )
                if hasattr(self.state_transaction, "prepare_resume"):
                    self.state_transaction.prepare_resume()
            _set_affine_operator_factor(
                self.full_space_operators, self.accepted_load_factor,
            )
            initial_snapshot = _load_snapshot(
                len(self.accepted_increments),
                self.accepted_load_factor,
                self.solution,
                zero=fresh,
                zero_fields=self.state_transaction is None,
                field_factory=self.snapshot_field_factory,
            )
            self.snapshots.append(initial_snapshot)
            for observer in self.accepted_observers:
                if not fresh and hasattr(observer, "prepare_resume"):
                    observer.prepare_resume(initial_snapshot)
                else:
                    observer.reset(initial_snapshot)
            if fresh:
                self._capture_constraint_dual(self.accepted_load_factor)
                self._capture_operator_duals(self.accepted_load_factor)
        except BaseException:
            self.solution.x.array[:] = initial_solution
            self.solution.x.scatter_forward()
            if self.state_transaction is not None:
                self.state_transaction.restore_accepted_boundary(
                    initial_transaction_state
                )
            self.snapshots[:] = initial_snapshots
            self.execution_events[:] = initial_events
            _restore_accepted_observers(initial_observer_state)
            if initial_boundary is not None:
                self.constraint_dual_history.restore_runtime_state(
                    initial_boundary["constraint_dual_history"]
                )
                self.operator_dual_history.restore_runtime_state(
                    initial_boundary["operator_dual_history"]
                )
            self._restore_operator_runtime_state(initial_operator_state)
            _set_affine_operator_factor(
                self.full_space_operators, self.accepted_load_factor,
            )
            raise

        pending_acceptance = None

        def acceptance_backup():
            return {
                "snapshots": list(self.snapshots),
                "observers": _snapshot_accepted_observers(
                    self.accepted_observers,
                    comm=self.solution.function_space.mesh.comm,
                ),
                "accepted_load_factor": self.accepted_load_factor,
                "accepted_increments": list(self.accepted_increments),
                "attempted_increments": list(self.attempted_increments),
                "next_increment_size": self.next_increment_size,
                "execution_events": list(self.execution_events),
                "checkpoints": list(self.checkpoints),
                "constraint_dual_history": (
                    self.constraint_dual_history.snapshot_runtime_state()
                ),
                "operator_dual_history": (
                    self.operator_dual_history.snapshot_runtime_state()
                ),
                "operator_state": self._operator_runtime_state(),
            }

        def restore_pending_acceptance():
            nonlocal pending_acceptance
            if pending_acceptance is None:
                return
            state = pending_acceptance
            self.snapshots[:] = state["snapshots"]
            _restore_accepted_observers(state["observers"])
            self.accepted_load_factor = state["accepted_load_factor"]
            self.accepted_increments[:] = state["accepted_increments"]
            self.attempted_increments[:] = state["attempted_increments"]
            self.next_increment_size = state["next_increment_size"]
            self.execution_events[:] = state["execution_events"]
            self.checkpoints[:] = state["checkpoints"]
            self.constraint_dual_history.restore_runtime_state(
                state["constraint_dual_history"]
            )
            self.operator_dual_history.restore_runtime_state(
                state["operator_dual_history"]
            )
            self._restore_operator_runtime_state(state["operator_state"])
            pending_acceptance = None

        def begin_trial():
            nonlocal pending_acceptance
            if pending_acceptance is not None:
                raise RuntimeError("The previous affine trial has no accepted or rolled-back boundary.")
            # Snapshot BEFORE any outer/inner trial mutates Operator State.
            # In particular an augmented multiplier may be provisional even
            # though its final displacement has reached inner equilibrium.
            pending_acceptance = acceptance_backup()

        def capture(index, factor, solution, solve_info):
            nonlocal pending_acceptance
            if pending_acceptance is None:
                # The unchanged distributed path has no external Operators
                # or nested equilibrium Procedure and snapshots at acceptance.
                pending_acceptance = acceptance_backup()
            save_by_increment = (
                self.output_every is not None and index % self.output_every == 0
            )
            save_by_factor = any(
                abs(factor - value) <= 1.0e-12 for value in self.output_factors
            )
            should_save = (
                save_by_increment or save_by_factor or abs(factor - 1.0) <= 1.0e-12
            )
            try:
                for operator in self.full_space_operators:
                    commit = getattr(operator, "commit_accepted", None)
                    if callable(commit):
                        commit()
                accepted_snapshot = _accepted_station(self, solution, index, factor, solve_info, should_save)
                for observer in self.accepted_observers:
                    observer.accept(accepted_snapshot)
                self._capture_constraint_dual(factor)
                self._capture_operator_duals(factor)
                if should_save:
                    self.snapshots.append(accepted_snapshot)
            except BaseException:
                restore_pending_acceptance()
                raise

        def accept_boundary(
            _solution,
            accepted_history,
            attempted_history,
            next_increment_size,
        ):
            """Synchronize and checkpoint one fully committed boundary."""

            nonlocal pending_acceptance
            if pending_acceptance is None:
                pending_acceptance = acceptance_backup()
            try:
                self.accepted_increments[:] = list(accepted_history)
                self.attempted_increments[:] = list(attempted_history)
                self.accepted_load_factor = float(accepted_history[-1].load_factor)
                self.next_increment_size = next_increment_size
                policy = self.checkpoint_policy
                if policy is not None:
                    increment = len(self.accepted_increments)
                    due = increment % int(policy.every) == 0
                    due = due or (
                        bool(policy.final)
                        and self.accepted_load_factor >= 1.0 - 1.0e-12
                    )
                    if due:
                        self.save_checkpoint(
                            policy.path(
                                step_name=self.name,
                                increment=increment,
                            ),
                            portable=bool(policy.portable),
                        )
                        _prune_affine_checkpoints(self)
            except BaseException:
                restore_pending_acceptance()
                raise
            pending_acceptance = None

        from .diagnostics import (
            SolveEventRecorder,
            StandardRunReporter,
            comm_of,
            compose_reporters,
        )

        recorder = SolveEventRecorder(self.execution_events)
        if self.progress is True:
            visible_reporter = StandardRunReporter(
                comm_of(self.solution),
                status_file=self.status_file,
            )
        elif self.progress in (False, None):
            visible_reporter = None
        else:
            visible_reporter = self.progress
        reporter = compose_reporters(recorder, visible_reporter)
        try:
            solution, info = solve_affine_nonlinear_path(
                self.residual_form,
                self.jacobian_form,
                self.solution,
                self.constraint,
                load_factors=self.load_factors,
                incrementation=self.incrementation,
                output_factors=self.output_factors,
                options=self.solver_options,
                on_increment=capture,
                on_accepted_boundary=accept_boundary,
                on_acceptance_failure=restore_pending_acceptance,
                on_trial_start=begin_trial,
                equilibrium_procedure=self._equilibrium_procedure,
                acceptance_check=self.acceptance_check,
                **({"inelastic_increment_measure": self.inelastic_increment_measure}
                   if getattr(self.incrementation, "inelastic_prediction_safety", None) is not None
                   else {}),
                state_transaction=self.state_transaction,
                full_space_operators=self.full_space_operators,
                stop_factor=selected_until,
                accepted_history=self.accepted_increments,
                attempted_history=self.attempted_increments,
                next_increment_size=self.next_increment_size,
                reporter=reporter,
                step_name=self.name,
                step_number=self.step_number,
            )
        except BaseException:
            # The serial solver restores nodal and material state for the
            # interrupted trial. Undo Step-level initialization only if this
            # call never advanced to a new accepted Operator boundary.
            if (initial_boundary is not None
                    and self.accepted_load_factor == initial_boundary["accepted_load_factor"]):
                self.snapshots[:] = initial_snapshots
                self.execution_events[:] = initial_events
                _restore_accepted_observers(initial_observer_state)
                self.accepted_load_factor = initial_boundary["accepted_load_factor"]
                self.accepted_increments[:] = initial_boundary["accepted_increments"]
                self.attempted_increments[:] = initial_boundary["attempted_increments"]
                self.next_increment_size = initial_boundary["next_increment_size"]
                self.checkpoints[:] = initial_boundary["checkpoints"]
                self.last_solve_info = initial_boundary["last_solve_info"]
                self.constraint_dual_history.restore_runtime_state(
                    initial_boundary["constraint_dual_history"]
                )
                self.operator_dual_history.restore_runtime_state(
                    initial_boundary["operator_dual_history"]
                )
                self._restore_operator_runtime_state(initial_operator_state)
                _set_affine_operator_factor(
                    self.full_space_operators, self.accepted_load_factor,
                )
            raise
        self.last_solve_info = info
        self.accepted_increments[:] = list(info.increments)
        self.attempted_increments[:] = list(info.attempts)
        self.accepted_load_factor = (
            self.accepted_load_factor
            if not info.increments
            else float(info.increments[-1].load_factor)
        )
        self.next_increment_size = info.next_increment_size
        return solution

    def _checkpoint_identity(self) -> dict[str, object]:
        """Return the partition-independent scientific identity of this path."""

        from .checkpointing import function_portable_identity

        transaction = self.state_transaction
        material = getattr(transaction, "material", getattr(self, "material", None))
        response = getattr(transaction, "response", getattr(self, "response", None))
        constraint_identity = (
            self.constraint.scientific_identity()
            if hasattr(self.constraint, "scientific_identity")
            else self.constraint.summary()
        )
        portable_nodal_state = (
            None
            if transaction is None or not hasattr(transaction, "portable_nodal_state")
            else transaction.portable_nodal_state()
        )
        solution_identity = (
            function_portable_identity(self.solution)
            if portable_nodal_state is None
            else {
                name: function_portable_identity(function)
                for name, function in sorted(portable_nodal_state.items())
            }
        )
        identity = {
            "step_name": self.name,
            "procedure": (
                self.procedure.summary()
                if hasattr(self.procedure, "summary")
                else self.procedure
            ),
            "material": (
                material.summary() if hasattr(material, "summary") else material
            ),
            "state_schema": (
                response.state.state_schema.summary() if response is not None else None
            ),
            "quadrature_degree": (
                None if response is None else int(response.state.degree)
            ),
            "incrementation": (
                self.incrementation.summary()
                if hasattr(self.incrementation, "summary")
                else self.incrementation
            ),
            "solver_options": (
                self.solver_options.summary()
                if hasattr(self.solver_options, "summary")
                else self.solver_options
            ),
            "solution": solution_identity,
            "constraint": constraint_identity,
            "accepted_history_recorders": {
                name: {"kind": type(recorder).__name__}
                for name, recorder in sorted(self.accepted_history_recorders.items())
            },
        }
        if getattr(self.incrementation, "inelastic_prediction_safety", None) is not None:
            identity["inelastic_increment_measure"] = self.inelastic_increment_measure
        if self.full_space_operators:
            identity["full_space_operators"] = tuple(
                operator.summary() for operator in self.full_space_operators
            )
        if self._equilibrium_procedure is not None:
            identity["equilibrium_procedure"] = self._equilibrium_procedure.summary()
        selected = self.solver_options
        if isinstance(selected, NewtonSolverOptions):
            selected = selected.for_affine_reduction()
        if isinstance(selected, AffineNewtonOptions) and selected.line_search == "basic":
            # Earlier affine basic mode still enforced Armijo decrease. Its
            # checkpoints must not silently inherit the corrected algorithm.
            identity["affine_full_step_policy"] = "finite_valid_trial_v1"
        return identity

    @staticmethod
    def _checkpoint_manifest_path(path) -> Path:
        selected = Path(path)
        if selected.name.endswith(".checkpoint.json"):
            return selected
        if selected.suffix:
            selected = selected.with_suffix("")
        return selected.with_name(selected.name + ".checkpoint.json")

    def save_checkpoint(self, path, *, portable: bool | None = None) -> Path:
        """Save one accepted affine state and its complete path evidence.

        The stable material route writes coordinate/cell-keyed state, which
        supports compatible MPI repartitioning when no external Operator is
        present. Stateful rigid-contact Operators are currently serial-only;
        their accepted State is stored alongside the material in v2.
        """

        if self.state_transaction is None:
            raise TypeError("Affine checkpointing requires a state transaction.")
        comm = self.solution.function_space.mesh.comm
        local_problem = None
        if (
            abs(
                float(self.state_transaction.accepted_factor)
                - self.accepted_load_factor
            )
            > 1.0e-12
        ):
            local_problem = (
                "Checkpointing is permitted only at a fully accepted material state."
            )
        elif not np.allclose(
            self.solution.x.array,
            self.state_transaction.accepted_solution.x.array,
            rtol=0.0,
            atol=1.0e-12,
        ):
            local_problem = "Checkpointing is permitted only when U equals U_ACCEPTED."
        elif any(
            getattr(operator, "has_prescribed_motion", False)
            for operator in self.full_space_operators
        ) and not self.operator_dual_history.complete(
            accepted_factor=self.accepted_load_factor,
        ):
            local_problem = (
                "Moving affine contact checkpoint requires the complete "
                "accepted force--coordinate path."
            )
        problems = object_allgather(comm, local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(f"Rank {rank}: {problems[rank]}")
        operator_states = self._operator_checkpoint_state()
        stateful_operators = any(state is not None for state in operator_states)
        # ``portable=False`` is retained for compatibility with the common
        # policy API; the public affine format is intentionally always portable.
        del portable
        from .checkpointing import (
            atomic_write_text,
            checkpoint_file_record,
            save_portable_state_bundle,
        )
        from .results import CheckpointRecord

        manifest = self._checkpoint_manifest_path(path)
        custom_nodal_state = (
            None
            if not hasattr(self.state_transaction, "portable_nodal_state")
            else self.state_transaction.portable_nodal_state()
        )
        nodal_state = (
            {
                "U": self.solution,
                "U_ACCEPTED": self.state_transaction.accepted_solution,
            }
            if custom_nodal_state is None
            else custom_nodal_state
        )
        bundle = save_portable_state_bundle(
            manifest,
            state=nodal_state,
        )
        quadrature = self.state_transaction.response.state.save(
            manifest.with_name(
                f"{manifest.name.removesuffix('.checkpoint.json')}."
                f"{bundle['generation']}.quadrature"
            ),
            material=self.state_transaction.material,
        )
        payload = {
            "schema": (
                "agentfem.affine-stateful-checkpoint.v2" if stateful_operators
                else "agentfem.affine-stateful-checkpoint.v1"
            ),
            "identity": self._checkpoint_identity(),
            "coordinate_name": "load_factor",
            "coordinate": self.accepted_load_factor,
            "writer_rank_count": int(self.solution.function_space.mesh.comm.size),
            "portable": True,
            "nodal_state": bundle["record"],
            "nodal_identity": bundle["identities"],
            "quadrature_state": checkpoint_file_record(quadrature),
            "accepted_increments": [
                item.as_dict() for item in self.accepted_increments
            ],
            "attempted_increments": [
                item.as_dict() for item in self.attempted_increments
            ],
            "next_increment_size": self.next_increment_size,
            "execution_events": [
                item.as_dict() if hasattr(item, "as_dict") else dict(item)
                for item in self.execution_events
            ],
            "accepted_observer_state": {
                name: recorder.checkpoint_state()
                for name, recorder in sorted(self.accepted_history_recorders.items())
                if hasattr(recorder, "checkpoint_state")
            },
            "constraint_dual_history": (
                self.constraint_dual_history.checkpoint_state()
            ),
            "operator_dual_history": (
                self.operator_dual_history.checkpoint_state()
            ),
        }
        if stateful_operators:
            payload["operator_accepted_state"] = list(operator_states)
        error = None
        if comm.rank == 0:
            try:
                atomic_write_text(
                    manifest,
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                )
            except Exception as exc:  # pragma: no cover - filesystem failure
                error = f"{type(exc).__name__}: {exc}"
        error = comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(f"Affine checkpoint manifest write failed: {error}")
        comm.barrier()
        record = CheckpointRecord(
            name=f"{self.name}_increment_{len(self.accepted_increments)}",
            path=manifest,
            schema=payload["schema"],
            step_name=self.name,
            coordinate_name="load_factor",
            coordinate_value=self.accepted_load_factor,
            portable=True,
            metadata={
                "accepted_increment_count": len(self.accepted_increments),
                "writer_rank_count": int(comm.size),
                "role": "accepted_state",
            },
        )
        self.checkpoints[:] = [
            item for item in self.checkpoints if item.path != manifest
        ]
        self.checkpoints.append(record)
        return manifest

    def load_checkpoint(self, path) -> None:
        """Atomically restore an accepted affine state and resume metadata."""

        if self.state_transaction is None:
            raise TypeError("Affine checkpointing requires a state transaction.")
        from .checkpointing import (
            load_portable_state_bundle,
            validate_checkpoint_record,
        )
        from .results import CheckpointRecord
        from .solvers import AffineLoadIncrementInfo

        manifest = self._checkpoint_manifest_path(path)
        comm = self.solution.function_space.mesh.comm
        envelope = None
        if comm.rank == 0:
            try:
                envelope = {
                    "payload": json.loads(manifest.read_text(encoding="utf-8")),
                    "error": None,
                }
            except Exception as exc:
                envelope = {
                    "payload": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        envelope = comm.bcast(envelope, root=0)
        if envelope["error"] is not None:
            raise RuntimeError(
                f"Affine checkpoint manifest read failed: {envelope['error']}"
            )
        payload = envelope["payload"]
        if payload.get("schema") not in (
            "agentfem.affine-stateful-checkpoint.v1",
            "agentfem.affine-stateful-checkpoint.v2",
        ):
            raise ValueError("Unsupported affine stateful checkpoint schema.")
        operator_states = payload.get("operator_accepted_state")
        if payload["schema"].endswith(".v2"):
            if not isinstance(operator_states, list) or len(operator_states) != len(
                self.full_space_operators
            ):
                raise ValueError("Affine checkpoint Operator State count differs.")
        elif operator_states is not None or any(
            getattr(operator, "friction_state", None) is not None
            for operator in self.full_space_operators
        ):
            raise ValueError("Affine friction State requires a v2 checkpoint.")
        current_identity = json.loads(
            json.dumps(self._checkpoint_identity(), sort_keys=True)
        )
        saved_identity = payload.get("identity")
        legacy_missing_observers: set[str] = set()
        if saved_identity != current_identity and isinstance(saved_identity, dict):
            saved_recorders = saved_identity.get("accepted_history_recorders")
            current_recorders = current_identity["accepted_history_recorders"]
            if isinstance(saved_recorders, dict):
                missing = set(current_recorders) - set(saved_recorders)
                # A newly introduced evidence recorder may read an older path
                # only if it explicitly knows how to mark missing history.
                # All other scientific identity fields must still match.
                if missing and all(
                    callable(getattr(
                        self.accepted_history_recorders[name],
                        "restore_missing_checkpoint_state", None,
                    ))
                    for name in missing
                ):
                    compatible_identity = dict(current_identity)
                    compatible_identity["accepted_history_recorders"] = {
                        name: record for name, record in current_recorders.items()
                        if name not in missing
                    }
                    if saved_identity == compatible_identity:
                        legacy_missing_observers = missing
        if saved_identity != current_identity and not legacy_missing_observers:
            raise ValueError(
                "Affine checkpoint material, state, mesh, increment/solver "
                "control, constraint equations, full-space Operator identity, "
                "or deformation history differ "
                "from the current analysis."
            )
        validation = None
        if comm.rank == 0:
            try:
                validate_checkpoint_record(
                    manifest.parent,
                    payload["nodal_state"],
                )
                quadrature_path = validate_checkpoint_record(
                    manifest.parent,
                    payload["quadrature_state"],
                )
                validation = {
                    "quadrature_path": str(quadrature_path),
                    "error": None,
                }
            except Exception as exc:
                validation = {
                    "quadrature_path": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        validation = comm.bcast(validation, root=0)
        if validation["error"] is not None:
            raise RuntimeError(
                f"Affine checkpoint payload validation failed: {validation['error']}"
            )
        quadrature_path = Path(validation["quadrature_path"])
        solution_backup = self.solution.x.array.copy()
        accepted_backup = self.state_transaction.accepted_solution.x.array.copy()
        transaction_backup = self.state_transaction.snapshot_runtime_state()
        operator_backup = self._operator_runtime_state()
        lifecycle_backup = {
            "accepted_load_factor": self.accepted_load_factor,
            "accepted_increments": list(self.accepted_increments),
            "attempted_increments": list(self.attempted_increments),
            "next_increment_size": self.next_increment_size,
            "execution_events": list(self.execution_events),
            "last_solve_info": self.last_solve_info,
            "snapshots": list(self.snapshots),
            "checkpoints": list(self.checkpoints),
            "constraint_dual_history": (
                self.constraint_dual_history.snapshot_runtime_state()
            ),
            "operator_dual_history": (
                self.operator_dual_history.snapshot_runtime_state()
            ),
        }
        observer_backup = {
            name: recorder.snapshot_runtime_state()
            for name, recorder in self.accepted_history_recorders.items()
            if hasattr(recorder, "snapshot_runtime_state")
        }
        try:
            custom_nodal_state = (
                None
                if not hasattr(self.state_transaction, "portable_nodal_state")
                else self.state_transaction.portable_nodal_state()
            )
            nodal_state = (
                {
                    "U": self.solution,
                    "U_ACCEPTED": self.state_transaction.accepted_solution,
                }
                if custom_nodal_state is None
                else custom_nodal_state
            )
            load_portable_state_bundle(
                manifest,
                state=nodal_state,
                record=payload["nodal_state"],
                identities=payload["nodal_identity"],
            )
            if custom_nodal_state is not None:
                restore_nodal_state = getattr(
                    self.state_transaction,
                    "restore_portable_nodal_state",
                    None,
                )
                if restore_nodal_state is None:
                    raise TypeError(
                        "A custom portable nodal-state provider must also "
                        "implement restore_portable_nodal_state()."
                    )
                restore_nodal_state(nodal_state)
            self.state_transaction.response.state.load(
                quadrature_path,
                material=self.state_transaction.material,
            )
            local_equal = np.allclose(
                self.solution.x.array,
                self.state_transaction.accepted_solution.x.array,
                rtol=0.0,
                atol=1.0e-12,
            )
            if not comm.allreduce(bool(local_equal), op=MPI.LAND):
                raise ValueError("Affine checkpoint U and U_ACCEPTED differ.")
            accepted = [
                AffineLoadIncrementInfo.from_dict(item)
                for item in payload["accepted_increments"]
            ]
            attempted = [
                AffineLoadIncrementInfo.from_dict(item)
                for item in payload["attempted_increments"]
            ]
            coordinate = float(payload["coordinate"])
            if not accepted or abs(accepted[-1].load_factor - coordinate) > 1.0e-12:
                raise ValueError(
                    "Affine checkpoint coordinate and accepted history disagree."
                )
            self.accepted_increments[:] = accepted
            self.attempted_increments[:] = attempted
            self.accepted_load_factor = coordinate
            self.next_increment_size = payload.get("next_increment_size")
            self.execution_events[:] = [
                SolveEvent.from_dict(item)
                for item in payload.get("execution_events", ())
            ]
            self.constraint_dual_history.restore_checkpoint_state(
                payload.get("constraint_dual_history"),
                accepted_factor=coordinate,
            )
            self.operator_dual_history.restore_checkpoint_state(
                payload.get("operator_dual_history"),
                accepted_factor=coordinate,
            )
            if any(
                getattr(operator, "has_prescribed_motion", False)
                for operator in self.full_space_operators
            ) and not self.operator_dual_history.complete(
                accepted_factor=coordinate,
            ):
                raise ValueError(
                    "Moving affine contact checkpoint lacks the complete "
                    "accepted force--coordinate path."
                )
            _set_affine_operator_factor(self.full_space_operators, coordinate)
            if operator_states is not None:
                for operator, state in zip(
                    self.full_space_operators, operator_states, strict=True,
                ):
                    restore = getattr(operator, "restore_accepted_state", None)
                    if callable(restore):
                        restore(state)
                    elif state is not None:
                        raise TypeError(
                            "Affine checkpoint has State for an Operator without restore."
                        )
                self._operator_checkpoint_state()
            self.state_transaction.accepted_factor = coordinate
            self.state_transaction.prepare_resume()
            observer_state = payload.get("accepted_observer_state", {})
            if set(observer_state) != (
                set(self.accepted_history_recorders) - legacy_missing_observers
            ):
                raise ValueError(
                    "Affine checkpoint observer history differs from the "
                    "current output lifecycle."
                )
            current_snapshot = _load_snapshot(
                len(accepted),
                coordinate,
                self.solution,
                solve_info=accepted[-1],
                field_factory=self.snapshot_field_factory,
            )
            for name, record in observer_state.items():
                recorder = self.accepted_history_recorders[name]
                if not hasattr(recorder, "restore_checkpoint_state"):
                    raise TypeError(f"Accepted observer {name!r} is not restartable.")
                recorder.restore_checkpoint_state(
                    record,
                    current_snapshot=current_snapshot,
                )
            for name in legacy_missing_observers:
                self.accepted_history_recorders[name].restore_missing_checkpoint_state(
                    current_snapshot=current_snapshot,
                )
        except Exception:
            self.solution.x.array[:] = solution_backup
            self.solution.x.scatter_forward()
            self.state_transaction.accepted_solution.x.array[:] = accepted_backup
            self.state_transaction.accepted_solution.x.scatter_forward()
            self.state_transaction.restore_runtime_state(transaction_backup)
            self.accepted_load_factor = lifecycle_backup["accepted_load_factor"]
            self.accepted_increments[:] = lifecycle_backup["accepted_increments"]
            self.attempted_increments[:] = lifecycle_backup["attempted_increments"]
            self.next_increment_size = lifecycle_backup["next_increment_size"]
            self.execution_events[:] = lifecycle_backup["execution_events"]
            self.last_solve_info = lifecycle_backup["last_solve_info"]
            self.snapshots[:] = lifecycle_backup["snapshots"]
            self.checkpoints[:] = lifecycle_backup["checkpoints"]
            self.constraint_dual_history.restore_runtime_state(
                lifecycle_backup["constraint_dual_history"]
            )
            self.operator_dual_history.restore_runtime_state(
                lifecycle_backup["operator_dual_history"]
            )
            self._restore_operator_runtime_state(operator_backup)
            _set_affine_operator_factor(
                self.full_space_operators, self.accepted_load_factor,
            )
            for name, state in observer_backup.items():
                recorder = self.accepted_history_recorders.get(name)
                if recorder is not None and hasattr(
                    recorder,
                    "restore_runtime_state",
                ):
                    recorder.restore_runtime_state(state)
            raise
        record = CheckpointRecord(
            name=f"{self.name}_restart_{len(self.accepted_increments)}",
            path=manifest,
            schema=payload["schema"],
            step_name=self.name,
            coordinate_name="load_factor",
            coordinate_value=self.accepted_load_factor,
            portable=True,
            metadata={
                "writer_rank_count": payload.get("writer_rank_count"),
                "reader_rank_count": int(comm.size),
                "restart_mode": "portable_coordinate_and_cell_keyed_state",
                "role": "restart_source",
            },
        )
        self.checkpoints.append(record)

    def solve_result(
        self,
        *,
        output=None,
        fields=(),
        strict_output: bool = False,
        metadata=None,
    ):
        """Solve and complete one affine nonlinear result lifecycle."""

        from .results._nonlinear_step import from_affine_nonlinear_step
        from .results.performance import attach_performance

        started = perf_counter()
        solution = self.solve()
        solve_seconds = perf_counter() - started
        result_started = perf_counter()
        result = from_affine_nonlinear_step(
            self,
            solution,
            output=output,
            fields=fields,
            strict_output=strict_output,
            metadata=metadata,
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
        from .input_effects import summary_of

        time_inputs = summary_of(None)
        summary = {
            "kind": "affine_nonlinear_variational_problem",
            "name": self.name,
            "solution": getattr(self.solution, "name", type(self.solution).__name__),
            "constraint": self.constraint.summary(),
            "load_factors": self.load_factors,
            "incrementation": (
                None if self.incrementation is None else self.incrementation.summary()
            ),
            "output_every": self.output_every,
            "output_factors": self.output_factors,
            "snapshot_count": len(self.snapshots),
            "accepted_observers": tuple(
                observer.summary() for observer in self.accepted_observers
            ),
            "execution_event_count": len(self.execution_events),
            "accepted_load_factor": self.accepted_load_factor,
            "accepted_increment_count": len(self.accepted_increments),
            "attempted_increment_count": len(self.attempted_increments),
            "next_increment_size": self.next_increment_size,
            "constraint_dual_sample_count": len(self.constraint_dual_history.records),
            "checkpoint_policy": (
                None
                if self.checkpoint_policy is None
                else self.checkpoint_policy.summary()
            ),
            "checkpoint_capabilities": self.checkpoint_capabilities().summary(
                policy=self.checkpoint_policy
            ),
            "checkpoint_count": len(self.checkpoints),
            "state_transaction": (
                None
                if self.state_transaction is None
                else (
                    self.state_transaction.summary()
                    if hasattr(self.state_transaction, "summary")
                    else {"kind": type(self.state_transaction).__name__}
                )
            ),
            "step_number": self.step_number,
            "time_inputs": time_inputs,
            "operator_lifecycle": {
                "kind": "affine_nonlinear_operator_lifecycle",
                "time_inputs": time_inputs,
                "operator_policy": (
                    "assemble_reduced_residual_and_tangent_each_attempt"
                ),
                "prepared_operator_reused": False,
                "rollback_policy": "restore_accepted_affine_coordinate",
            },
            "solver": (
                self.solver_options.summary()
                if self.solver_options is not None
                else AffineNewtonOptions().summary()
            ),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
            "procedure": (None if self.procedure is None else self.procedure.summary()),
            "result_field_recovery": (
                "provider" if self.result_field_recovery is not None else "default"
            ),
            "result_field_role": self.result_field_role,
        }
        if hasattr(self, "mixed_formulation"):
            summary["numerical_formulation"] = dict(self.mixed_formulation)
        return summary


def _prune_affine_checkpoints(step) -> None:
    """Apply the common retention policy to portable affine checkpoints."""

    policy = getattr(step, "checkpoint_policy", None)
    keep_last = None if policy is None else getattr(policy, "keep_last", None)
    scheduled = [
        record
        for record in step.checkpoints
        if record.metadata.get("role") != "restart_source"
    ]
    if keep_last is None or len(scheduled) <= int(keep_last):
        return
    from .checkpointing import remove_serial_checkpoint, remove_stateful_checkpoint

    obsolete = scheduled[: -int(keep_last)]
    comm = step.solution.function_space.mesh.comm
    for record in obsolete:
        if record.portable:
            remove_stateful_checkpoint(
                record.path,
                comm=comm,
                expected_schema=record.schema,
            )
        else:
            remove_serial_checkpoint(
                record.path,
                comm=comm,
                expected_schema=record.schema,
            )
    removed = {id(record) for record in obsolete}
    step.checkpoints[:] = [
        record for record in step.checkpoints if id(record) not in removed
    ]


def _prune_nonlinear_checkpoints(step) -> None:
    """Apply retention to portable ordinary nonlinear checkpoints."""

    policy = getattr(step, "checkpoint_policy", None)
    keep_last = None if policy is None else getattr(policy, "keep_last", None)
    scheduled = [
        record
        for record in step.checkpoints
        if record.metadata.get("role") != "restart_source"
    ]
    if keep_last is None or len(scheduled) <= int(keep_last):
        return
    from .checkpointing import remove_stateful_checkpoint

    obsolete = scheduled[: -int(keep_last)]
    comm = step.solution.function_space.mesh.comm
    for record in obsolete:
        remove_stateful_checkpoint(
            record.path,
            comm=comm,
            expected_schema=record.schema,
        )
    removed = {id(record) for record in obsolete}
    step.checkpoints[:] = [
        record for record in step.checkpoints if id(record) not in removed
    ]


def _snapshot_accepted_observers(
    observers,
    *,
    comm=None,
) -> tuple[tuple[object, object], ...]:
    """Capture every accepted-history observer before a boundary mutation."""

    snapshots = []
    local_problem = None
    try:
        for observer in observers:
            capture = getattr(observer, "snapshot_runtime_state", None)
            restore = getattr(observer, "restore_runtime_state", None)
            if not callable(capture) or not callable(restore):
                raise TypeError(
                    "Accepted-increment observers must provide "
                    "snapshot_runtime_state() and restore_runtime_state() so "
                    "output/checkpoint failures cannot split the solve lifecycle; "
                    f"got {type(observer).__name__}."
                )
            snapshots.append((observer, capture()))
    except BaseException as exc:
        if comm is None or comm.size == 1:
            raise
        local_problem = f"{type(exc).__name__}: {exc}"
    if comm is not None and comm.size > 1:
        problems = object_allgather(comm, local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(
                f"Rank {rank}: accepted-observer state snapshot failed: "
                f"{problems[rank]}"
            )
    return tuple(snapshots)


def _restore_accepted_observers(snapshots) -> None:
    """Restore observers captured by ``_snapshot_accepted_observers``."""

    for observer, state in snapshots:
        observer.restore_runtime_state(state)


@dataclass(frozen=True)
class AcceptedLoadStation:
    """Accepted scalar coordinate for explicitly field-free observers.

    Unlike a saved field snapshot this does not own a copied solution. Legacy
    observers receive full snapshots unless they explicitly opt out.
    """

    index: int
    load_factor: float
    solve_info: object | None = None


@dataclass(frozen=True)
class LoadIncrementSnapshot:
    """A copied solution state at one nonlinear load factor."""

    index: int
    load_factor: float
    solution: object
    solve_info: object | None = None
    fields: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "index": self.index,
            "load_factor": self.load_factor,
            "solution": getattr(self.solution, "name", type(self.solution).__name__),
            "fields": tuple(self.fields),
            "solve": (None if self.solve_info is None else self.solve_info.as_dict()),
        }


def _accepted_station(step, solution, index, factor, solve_info, save):
    """Both procedures honor observers' explicit opt-out from field copies."""
    if save or any(getattr(observer, "requires_field_snapshot", True)
                   for observer in step.accepted_observers):
        return _load_snapshot(index, factor, solution, solve_info=solve_info,
                              field_factory=step.snapshot_field_factory)
    if step.accepted_observers:
        return AcceptedLoadStation(index, factor, solve_info)
    return None


def _load_snapshot(
    index: int,
    load_factor: float,
    solution,
    *,
    solve_info=None,
    zero: bool = False,
    zero_fields: bool | None = None,
    field_factory=None,
) -> LoadIncrementSnapshot:
    auxiliary = {}
    selected = solution.value if hasattr(solution, "value") else solution
    if field_factory is not None:
        # Do not enter a ghost update if field recovery failed on a peer.
        selected, auxiliary = _increment_call(selected.function_space.mesh.comm, field_factory)
    copied = fem.Function(
        selected.function_space,
        name=getattr(selected, "name", "Solution"),
    )
    if not zero:
        copied.x.array[:] = selected.x.array
        copied.x.scatter_forward()
    selected_zero_fields = bool(zero) if zero_fields is None else bool(zero_fields)
    copied_fields = {}
    for name, value in dict(auxiliary).items():
        source = getattr(value, "function", value)
        field_copy = fem.Function(
            source.function_space,
            name=getattr(source, "name", str(name)),
        )
        if not selected_zero_fields:
            field_copy.x.array[:] = source.x.array
            field_copy.x.scatter_forward()
        if all(hasattr(value, item) for item in ("points", "weights", "value_shape")):
            from .constitutive.quadrature import QuadratureField

            copied_fields[str(name)] = QuadratureField(
                function=field_copy,
                points=np.asarray(value.points, dtype=float).copy(),
                weights=np.asarray(value.weights, dtype=float).copy(),
                value_shape=tuple(value.value_shape),
            )
        else:
            copied_fields[str(name)] = field_copy
    return LoadIncrementSnapshot(
        index=int(index),
        load_factor=float(load_factor),
        solution=copied,
        solve_info=solve_info,
        fields=copied_fields,
    )


def _describe_asset(asset) -> object:
    if hasattr(asset, "summary"):
        return asset.summary()
    if hasattr(asset, "as_dict"):
        return asset.as_dict()
    return getattr(asset, "name", type(asset).__name__)


__all__ = (
    "AffineNonlinearVariationalProblem",
    "IncrementalNonlinearVariationalProblem",
    "LoadIncrementSnapshot",
    "NonlinearLoadIncrementInfo",
    "NonlinearLoadPathInfo",
)
