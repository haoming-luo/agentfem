# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Global quasi-static small-strain creep with committed quadrature state."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem, has_petsc
from mpi4py import MPI

if has_petsc:
    from dolfinx.fem import petsc as fem_petsc

from ._prescribed_loading import scale_prescribed_values as _scale_prescribed_values
from .. import _axisymmetric
from .._mpi_collectives import object_allgather
from .. import amplitudes
from .. import checkpointing
from .. import procedures
from .. import steps as step_controls
from .._problem_fields import compiled_reaction_field
from ..backends import _newton
from ..backends._compiled_forms import compile_integral
from ..forms import _material_equilibrium
from ..constitutive import elasticity
from ..constitutive.creep import IsotropicCreepMaterial
from ..constitutive._creep_plasticity import CreepPlasticityMaterial
from ..constitutive.creep import von_mises
from ..constitutive.quadrature import (
    CreepQuadratureState,
    QuadratureField,
    QuadratureMaterialMap,
)
from ..diagnostics import _step_reporter
from ..events import SolveEvent
from ..solvers import NewtonSolverOptions, newton, solve_matrix_system, create_ksp
from ..kernel._incremental_runtime import (
    NewtonCorrection,
    NewtonEvaluation,
    NewtonEvaluationRejection,
    run_newton_attempt,
)
from ._prescribed_temperature import validate_temperature_time_unit


@dataclass(frozen=True)
class CreepIncrementInfo:
    increment: int
    attempt: int
    start_factor: float
    end_factor: float
    start_time: float
    end_time: float
    converged: bool
    iterations: int
    initial_residual_norm: float
    residual_norm: float
    creeping_points: int
    maximum_creep_increment: float
    creep_strain_error_estimate: float
    maximum_local_iterations: int
    minimum_temperature: float | None = None
    maximum_temperature: float | None = None
    rejection_reason: str | None = None
    maximum_plastic_increment: float = 0.0

    def as_dict(self) -> dict[str, object]:
        def finite_or_none(value):
            selected = float(value)
            return selected if np.isfinite(selected) else None

        return {
            "increment": self.increment,
            "attempt": self.attempt,
            "start_factor": self.start_factor,
            "end_factor": self.end_factor,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "time_increment": self.end_time - self.start_time,
            "converged": self.converged,
            "iterations": self.iterations,
            "initial_residual_norm": finite_or_none(self.initial_residual_norm),
            "residual_norm": finite_or_none(self.residual_norm),
            "creeping_points": self.creeping_points,
            "maximum_creep_increment": finite_or_none(
                self.maximum_creep_increment
            ),
            "creep_strain_error_estimate": finite_or_none(
                self.creep_strain_error_estimate
            ),
            "maximum_local_iterations": self.maximum_local_iterations,
            "minimum_temperature": self.minimum_temperature,
            "maximum_temperature": self.maximum_temperature,
            "rejection_reason": self.rejection_reason,
            "maximum_plastic_increment": finite_or_none(self.maximum_plastic_increment),
        }

    @classmethod
    def from_dict(cls, record: dict[str, object]) -> "CreepIncrementInfo":
        return cls(
            increment=int(record["increment"]),
            attempt=int(record["attempt"]),
            start_factor=float(record["start_factor"]),
            end_factor=float(record["end_factor"]),
            start_time=float(record["start_time"]),
            end_time=float(record["end_time"]),
            converged=bool(record["converged"]),
            iterations=int(record["iterations"]),
            initial_residual_norm=(
                float("inf")
                if record["initial_residual_norm"] is None
                else float(record["initial_residual_norm"])
            ),
            residual_norm=(
                float("inf")
                if record["residual_norm"] is None
                else float(record["residual_norm"])
            ),
            creeping_points=int(record["creeping_points"]),
            maximum_creep_increment=(
                float("inf")
                if record["maximum_creep_increment"] is None
                else float(record["maximum_creep_increment"])
            ),
            creep_strain_error_estimate=(
                0.0
                if record.get("creep_strain_error_estimate") is None
                else float(record["creep_strain_error_estimate"])
            ),
            maximum_local_iterations=int(record["maximum_local_iterations"]),
            minimum_temperature=(
                None
                if record.get("minimum_temperature") is None
                else float(record["minimum_temperature"])
            ),
            maximum_temperature=(
                None
                if record.get("maximum_temperature") is None
                else float(record["maximum_temperature"])
            ),
            rejection_reason=record.get("rejection_reason"),
            maximum_plastic_increment=float(record.get("maximum_plastic_increment") or 0.0),
        )


@dataclass(frozen=True)
class CreepPathInfo:
    increments: tuple[CreepIncrementInfo, ...]
    attempts: tuple[CreepIncrementInfo, ...]
    duration: float
    incrementation: object

    @property
    def converged(self) -> bool:
        return (
            bool(self.increments)
            and all(item.converged for item in self.increments)
            and bool(self.attempts)
            and self.attempts[-1].converged
        )

    @property
    def completed_step(self) -> bool:
        return self.converged and abs(self.increments[-1].end_time - self.duration) <= (
            1.0e-12 * max(1.0, self.duration)
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "implicit_creep_time_path",
            "converged": self.converged,
            "completed_step": self.completed_step,
            "duration": self.duration,
            "accepted_increment_count": len(self.increments),
            "attempt_count": len(self.attempts),
            "incrementation": self.incrementation.summary(),
            "increments": [item.as_dict() for item in self.increments],
            "attempts": [item.as_dict() for item in self.attempts],
        }


@dataclass(frozen=True)
class CreepEnergyFrame:
    """Accepted work and energy evidence for one physical-time increment."""

    time: float
    load_amplitude: float
    elastic_strain_energy: float
    creep_dissipation_increment: float
    creep_dissipation: float
    internal_energy: float
    generalized_reaction: float | None = None
    natural_load_work: float | None = None
    prescribed_motion_work: float | None = None
    external_work: float | None = None
    mechanical_energy_residual: float | None = None
    plastic_work: float = 0.0
    plastic_stored_energy: float = 0.0
    plastic_dissipation: float = 0.0
    plastic_backward_euler_dissipation: float = 0.0
    initial_elastic_strain_energy: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, record: dict[str, object]) -> "CreepEnergyFrame":
        elastic = float(record["elastic_strain_energy"])
        dissipation = float(record["creep_dissipation"])
        defaults = {
            "load_amplitude": 1.0,
            "internal_energy": elastic + dissipation,
            "generalized_reaction": None,
            "natural_load_work": None,
            "prescribed_motion_work": None,
            "external_work": None,
            "mechanical_energy_residual": None,
            "plastic_work": 0.0,
            "plastic_stored_energy": 0.0,
            "plastic_dissipation": 0.0,
            "plastic_backward_euler_dissipation": 0.0,
            "initial_elastic_strain_energy": None,
        }
        values = {}
        for name in cls.__dataclass_fields__:
            selected = record.get(name, defaults.get(name))
            values[name] = None if selected is None else float(selected)
        return cls(**values)


@dataclass
class ImplicitCreepStep:
    """Adaptive backward-Euler creep step with global Newton equilibrium."""

    name: str
    solution: object
    material: IsotropicCreepMaterial | QuadratureMaterialMap
    state: CreepQuadratureState
    residual_form: object
    tangent_form: object
    external_force: object | None
    load_factor: object
    amplitude: amplitudes.Amplitude
    temperature: object | None
    bcs: tuple[object, ...]
    prescribed_values: tuple[tuple[object, np.ndarray, object], ...]
    time_dependent_constraints: tuple[object, ...]
    duration: float
    incrementation: object
    solver_options: NewtonSolverOptions
    creep_strain_error_tolerance: float | None = None
    time_unit: str | None = None
    material_points: tuple = ()
    unit_system: object | None = None
    study: object | None = None
    progress: object = True
    status_file: object | None = None
    step_number: int = 1
    heat_fraction: float | None = None
    thermal_constraints: tuple = ()
    coupling_options: dict | None = None
    _heat_coupling: object = field(default=None, init=False, repr=False)
    procedure: object = field(default_factory=procedures.implicit_creep)
    accepted_time: float = field(default=0.0, init=False)
    last_solve_info: CreepPathInfo | None = field(default=None, init=False)
    checkpoints: list[object] = field(default_factory=list, init=False)
    accepted_increments: list[CreepIncrementInfo] = field(default_factory=list, init=False)
    attempted_increments: list[CreepIncrementInfo] = field(default_factory=list, init=False)
    execution_events: list[object] = field(default_factory=list, init=False)
    energy_history: list[CreepEnergyFrame] = field(default_factory=list, init=False)
    next_increment_size: float | None = field(default=None, init=False)
    _strain_evaluator: object = field(init=False, repr=False)
    _point_history: object = field(default=None, init=False, repr=False)
    _initial_elastic_energy: float | None = field(default=None, init=False, repr=False)
    _increment_field: object = field(default=None, init=False, repr=False)
    _increment_strain_evaluator: object = field(default=None, init=False, repr=False)
    _energy_integrals: dict = field(default_factory=dict, init=False, repr=False)

    def checkpoint_capabilities(self) -> checkpointing.CheckpointCapabilities:
        coupled = isinstance(getattr(self, "material", None), CreepPlasticityMaterial)
        heated = self._heat_coupling is not None
        return checkpointing.CheckpointCapabilities(
            schemas=(("agentfem.implicit-creep-checkpoint.v1",) if heated else (
                "agentfem.implicit-creep-checkpoint.v2",
                "agentfem.implicit-creep-checkpoint.v1",
            )),
            boundary="accepted_increment",
            payload_scope="full_restart_state",
            state_components=(
                "accepted displacement",
                "joint quadrature creep/plastic state" if coupled else "quadrature creep state",
                "time-path and energy ledgers",
                "solver continuation controls",
                *(("solved temperature and heat ledger",) if heated else ()),
            ),
            atomic_publication=True,
            rank_count_portability="unsupported" if coupled or heated else "requires_portable_policy",
            identity_scope=(
                "mesh and function space",
                "material and quadrature schema",
                "temperature, loading, and time controls",
            ),
            limitations=(
                "serial layout checkpoints are not portable",
                "distributed writes require the portable format",
            ),
            evidence=(("serial joint thermal/creep continuation in v1 format",) if heated else
                      ("serial joint-state continuation in v1/v2 formats",) if coupled
                      else ("MPI cross-rank-count portable restart",)),
        )

    def __post_init__(self) -> None:
        self.duration = float(self.duration)
        if not np.isfinite(self.duration) or self.duration <= 0.0:
            raise ValueError("Implicit creep duration must be finite and positive.")
        if self.creep_strain_error_tolerance is not None:
            self.creep_strain_error_tolerance = float(
                self.creep_strain_error_tolerance
            )
            if (
                not np.isfinite(self.creep_strain_error_tolerance)
                or self.creep_strain_error_tolerance <= 0.0
            ):
                raise ValueError(
                    "creep_strain_error_tolerance must be finite and positive."
                )
        if self.time_unit is not None:
            self.time_unit = str(self.time_unit).strip()
            if not self.time_unit:
                raise ValueError("time_unit must be nonempty when declared.")
        validate_temperature_time_unit(self.temperature, self.time_unit)
        materials = (
            tuple(self.material.materials.values())
            if isinstance(self.material, QuadratureMaterialMap)
            else (self.material,)
        )
        requires_temperature = any(item.requires_temperature for item in materials)
        if requires_temperature and self.temperature is None:
            raise ValueError(
                "Temperature-dependent creep or thermoelasticity requires "
                "temperature=... in kelvin."
            )
        if not requires_temperature and self.temperature is not None and self.heat_fraction is None:
            raise ValueError(
                "temperature=... was supplied to an isothermal creep material."
            )
        self._strain_evaluator = self.state.compile_strain(
            elasticity.embedded_strain(self.solution, study=self.study)
        )
        if self.external_force is not None:
            expr = self.external_force.expression
            if has_petsc:
                # Reuse the same per-facet integration table as equilibrium,
                # including independently tagged and overlapping loads.
                from ..assembly import make_form
                self._load_form = make_form(expr)
            else:
                from ..backends._serial_linear import _terms
                self._load_form = _terms(expr, self.solution.function_space)
        domain = self.solution.function_space.mesh
        element_degree = int(self.solution.function_space.element.basix_element.degree)
        reduced_tensor_rule = (
            domain.topology.cell_name() in {"quadrilateral", "hexahedron"}
            and self.state.degree < 2 * element_degree
        )
        # Retain the established iteration path for explicitly underintegrated
        # tensor elements. Their unstabilized null modes are sensitive even to
        # algebraically equivalent assembly and need a separate formulation fix.
        if (isinstance(self.material, IsotropicCreepMaterial)
                and not self.material.requires_temperature and not reduced_tensor_rule):
            self._increment_field = fem.Function(self.solution.function_space)
            self._increment_strain_evaluator = self.state.compile_strain(
                elasticity.embedded_strain(self._increment_field, study=self.study)
            )
        self.material_points = tuple(self.material_points)
        if self.heat_fraction is not None:
            from ._creep_heat import CreepHeatCoupling
            self._heat_coupling = CreepHeatCoupling(self)
        elif self.thermal_constraints or self.coupling_options is not None:
            raise ValueError("Thermal constraints/coupling options require heat_fraction.")
        if self.material_points:
            if _axisymmetric.is_axisymmetric(self.study):
                raise NotImplementedError("Material point histories currently admit Cartesian 3D creep Steps only.")
            from ..results.material_points import MaterialPointHistoryRequest, _MaterialPointRecorder

            if not all(isinstance(item, MaterialPointHistoryRequest) for item in self.material_points):
                raise TypeError("material_points must contain results.material_point(...) requests.")

            stress_unit = getattr(self.unit_system, "stress", None)
            channels = {
                "S": {"shape": [3, 3], "unit": stress_unit, "measure": "Cauchy stress; Cartesian tensor"},
                "E": {"shape": [3, 3], "unit": "1", "measure": "total infinitesimal strain; tensor shear, not engineering shear"},
            }
            for key, source in self.state.transaction.committed.items():
                channels[source.function.name] = {
                    "shape": list(source.value_shape),
                    "unit": stress_unit if key in {"backstresses", "isotropic_hardening"} else "1",
                    "measure": key + "; accepted constitutive state",
                }
            if self.temperature is not None:
                channels["TEMP"] = {"shape": [], "unit": "K", "measure": "absolute temperature at the same integration point"}
            self._point_history = _MaterialPointRecorder(
                self.material_points, self.state.stress, channels=channels, time_unit=self.time_unit,
                regions=self.material if isinstance(self.material, QuadratureMaterialMap) else None,
                scientific_identity={"step": self._portable_checkpoint_identity(),
                                     "units": None if self.unit_system is None else self.unit_system.summary()},
            )

    @property
    def material_point_histories(self):
        """Copies of co-located histories, including when the Step is paused."""
        return () if self._point_history is None else self._point_history.histories()

    def _prepare_point_frame(self, time):
        if self._point_history is None:
            return None
        values = {"S": self.state.stress.values,
                  "E": self.state.evaluate_strain(self._strain_evaluator)}
        for key, source in self.state.transaction.committed.items():
            values[source.function.name] = self.state.transaction.trial[key].values
        if self.temperature is not None:
            values["TEMP"] = self._temperature_values()
        return self._point_history.prepare(time, values)

    def _restore_point_history(self, payload):
        if self._point_history is None:
            if payload is not None:
                raise ValueError("Checkpoint contains material point histories; declare the same requests to continue.")
        else:
            times = [item.end_time for item in self.accepted_increments]
            if (times[-1] if times else 0.) != self.accepted_time:
                raise ValueError("Material point history endpoint differs from accepted Step time.")
            self._point_history.restore(payload, accepted_times=times)

    def _point_selection_identity(self):
        # An extra scientific key makes older readers reject a checkpoint
        # whose accepted point histories they cannot preserve.
        if not self.material_points:
            return {}
        return {"material_points": [item.selection()
                                    for item in self.material_points],
                "point_history_units": None if self.unit_system is None else self.unit_system.summary()}

    def _validate_point_history(self):
        if self._point_history is None:
            if self.material_points:
                raise ValueError("Declare material_points when constructing the Step, not during continuation.")
            return
        self._point_history.validate_reference()
        current = json.loads(json.dumps({
            "step": self._portable_checkpoint_identity(),
            "units": None if self.unit_system is None else self.unit_system.summary(),
        }))
        if (current != self._point_history.identity["scientific_identity"]
                or self.time_unit != self._point_history.time_unit):
            raise ValueError("Material point history scientific contract changed after Step construction.")

    @property
    def accepted_factor(self) -> float:
        return self.accepted_time / self.duration

    def solve(self, *, until: float | None = None):
        """Advance to a physical time, or to the full step duration."""
        if getattr(self, "_mechanical_solve_active", False):
            raise RuntimeError("A creep step cannot be solved recursively from its callback.")
        self._mechanical_solve_active = True
        self._mechanical_ksp = None
        self._mechanical_solver_options = None
        self._mechanical_matrix = None
        try:
            # Thermal corrections have their own operator. Share only the
            # mechanical analysis across the coupled iterations of this run.
            with _newton.correction_plan(self.solver_options) as plan:
                return self._solve_path(until=until, plan=plan)
        finally:
            if self._mechanical_ksp is not None:
                self._mechanical_ksp.destroy()
                self._mechanical_ksp = None
            if self._mechanical_matrix is not None:
                self._mechanical_matrix.destroy()
                self._mechanical_matrix = None
            try:
                if self._heat_coupling is not None:
                    self._heat_coupling.close()
            finally:
                self._mechanical_solve_active = False

    def _solve_path(self, *, until: float | None = None, plan=None):

        self._validate_point_history()
        selected_until = self.duration if until is None else float(until)
        if not self.accepted_time < selected_until <= self.duration:
            raise ValueError(
                "until must be greater than accepted_time and no larger than duration."
            )
        until_factor = selected_until / self.duration
        reporter = self._reporter()
        accepted_factor = self.accepted_factor
        proposed_size = (
            (
                self.incrementation.initial
                if self.next_increment_size is None
                else self.next_increment_size
            )
            if isinstance(self.incrementation, step_controls.AutomaticIncrementation)
            else self.incrementation.load_factors[0]
        )
        consecutive_cutbacks = 0
        self._emit(
            reporter,
            SolveEvent(
                "step_started",
                self.name,
                step_number=self.step_number,
                incrementation="implicit creep / "
                + self.incrementation.summary()["kind"],
                time=self.accepted_time,
            ),
        )
        self._apply_loading(self.accepted_time)
        # A resumed window already has an accepted response (also after
        # checkpoint restore). Recomputing it discards the algorithmic tangent
        # before the first rollback snapshot.
        if self.accepted_time == 0.:
            self.state.refresh_response(
                self.state.evaluate_strain(self._strain_evaluator),
                self.material,
                temperature_values=self._temperature_values(),
            )
        if not self.energy_history:
            self._initial_elastic_energy = (
                self._elastic_strain_energy() if self.accepted_time == 0.0 else None
            )
        while accepted_factor < until_factor - 1.0e-12:
            increment = len(self.accepted_increments) + 1
            if isinstance(self.incrementation, step_controls.AutomaticIncrementation):
                if len(self.accepted_increments) >= self.incrementation.max_increments:
                    raise RuntimeError(
                        "Implicit creep reached max_increments before the step end."
                    )
                target_factor = min(until_factor, accepted_factor + proposed_size)
            else:
                remaining = [
                    value
                    for value in self.incrementation.load_factors
                    if value > accepted_factor + 1.0e-12
                ]
                if not remaining:
                    raise RuntimeError(
                        "Fixed incrementation has no point beyond restored creep time."
                    )
                target_factor = min(until_factor, remaining[0])
            start_time = accepted_factor * self.duration
            end_time = target_factor * self.duration
            attempt = consecutive_cutbacks + 1
            self._emit(
                reporter,
                SolveEvent(
                    "increment_started",
                    self.name,
                    step_number=self.step_number,
                    increment=increment,
                    attempt=attempt,
                    start_factor=accepted_factor,
                    target_factor=target_factor,
                    time=end_time,
                ),
            )
            displacement_snapshot = self.solution.x.array.copy()
            state_snapshot = self.state.snapshot()
            heat_snapshot = None if self._heat_coupling is None else self._heat_coupling.snapshot()
            stress_snapshot = self.state.stress.values.copy()
            tangent_snapshot = self.state.tangent.values.copy()
            plastic_energy_snapshot = {
                key: np.asarray(value).copy()
                for key, value in getattr(self.state, "plastic_energy_increments", {}).items()
            }
            start_temperature_values = self._temperature_values()
            start_reaction_values = self.reaction_field().x.array.copy()

            def restore_trial(saved=(displacement_snapshot, state_snapshot, stress_snapshot,
                                     tangent_snapshot, plastic_energy_snapshot, start_time, heat_snapshot)):
                displacement, material_state, stress, tangent, plastic_energy, accepted_time, heat = saved
                self.solution.x.array[:] = displacement
                self.solution.x.scatter_forward()
                self.state.restore(material_state)
                self.state.stress.assign(stress)
                self.state.tangent.assign(tangent)
                if hasattr(self.state, "plastic_energy_increments"):
                    self.state.plastic_energy_increments = plastic_energy
                self.accepted_time = accepted_time
                if self._heat_coupling is not None:
                    self._heat_coupling.restore(heat)
                self._apply_loading(accepted_time)

            try:
                self._apply_loading(end_time)
                info = self._solve_increment(
                    increment=increment,
                    attempt=attempt,
                    shared_plan=plan,
                    start_factor=accepted_factor,
                    target_factor=target_factor,
                    start_time=start_time,
                    end_time=end_time,
                    reporter=reporter,
                )
            except BaseException:
                restore_trial()
                self._update_solve_info()
                raise
            if info.converged and self.creep_strain_error_tolerance is not None:
                try:
                    error_estimate = self._creep_strain_error_estimate(
                        stress_snapshot,
                        self.state.stress.values,
                        time_start=start_time,
                        time_end=end_time,
                        temperature_start=start_temperature_values,
                        temperature_end=self._temperature_values(),
                    )
                except BaseException:
                    restore_trial()
                    self._update_solve_info()
                    raise
                info = replace(
                    info,
                    creep_strain_error_estimate=error_estimate,
                )
                if error_estimate > self.creep_strain_error_tolerance:
                    info = replace(
                        info,
                        converged=False,
                        rejection_reason=(
                            "creep strain-rate integration estimate "
                            f"{error_estimate:.6g} exceeds "
                            f"{self.creep_strain_error_tolerance:.6g}"
                        ),
                    )
            if (
                info.converged
                and isinstance(self.incrementation, step_controls.AutomaticIncrementation)
                and self.incrementation.maximum_inelastic_increment is not None
                and max(info.maximum_creep_increment, info.maximum_plastic_increment)
                > self.incrementation.maximum_inelastic_increment
            ):
                info = replace(
                    info,
                    converged=False,
                    rejection_reason=(
                        "maximum equivalent creep-strain increment or plastic increment "
                        f"{max(info.maximum_creep_increment, info.maximum_plastic_increment):.6g} exceeds "
                        f"{self.incrementation.maximum_inelastic_increment:.6g}"
                    ),
                )
            point_frame = None
            if info.converged and self._point_history is not None:
                try:
                    point_frame = self._prepare_point_frame(end_time)
                except BaseException:
                    restore_trial()
                    self._update_solve_info()
                    raise
            self.attempted_increments.append(info)
            if info.converged:
                energy_count = len(self.energy_history)
                publication_failure = None
                try:
                    self.state.commit()
                    self.accepted_time = end_time
                    self._record_energy(
                        end_time,
                        state_snapshot,
                        previous_displacement=displacement_snapshot,
                        start_time=start_time,
                        start_reaction_values=start_reaction_values,
                    )
                    if self._heat_coupling is not None:
                        self._heat_coupling.commit(end_time)
                except BaseException as exc:
                    publication_failure = exc
                # All ranks have finished the energy phase before publishing
                # accepted counters. A rank-local failure after assembly must
                # reject the same window everywhere, including its new ledger.
                comm = self.state.domain.comm
                if comm.size > 1:
                    errors = object_allgather(comm,
                        None if publication_failure is None
                        else f"{type(publication_failure).__name__}: {publication_failure}"
                    )
                    if publication_failure is None and any(error is not None for error in errors):
                        publication_failure = RuntimeError(
                            f"Accepted creep energy publication failed on another rank: {errors}"
                        )
                if publication_failure is not None:
                    # State, physical time and its accepted evidence form one
                    # transaction. A recording failure must not leave a newer
                    # constitutive state paired with older restart histories.
                    restore_trial()
                    del self.energy_history[energy_count:]
                    self.attempted_increments[-1] = replace(info, converged=False,
                        rejection_reason=f"accepted energy recording failed: {type(publication_failure).__name__}")
                    self._update_solve_info()
                    raise publication_failure
                self.accepted_increments.append(info)
                accepted_size = target_factor - accepted_factor
                accepted_factor = target_factor
                self.accepted_time = end_time
                if point_frame is not None:
                    self._point_history.frames.append(point_frame)
                consecutive_cutbacks = 0
                if isinstance(self.incrementation, step_controls.AutomaticIncrementation):
                    proposed_size = self.incrementation.after_convergence(
                        accepted_size,
                        info.iterations,
                    )
                    self.next_increment_size = proposed_size
                self._emit(
                    reporter,
                    SolveEvent(
                        "increment_converged",
                        self.name,
                        step_number=self.step_number,
                        increment=increment,
                        attempt=attempt,
                        start_factor=info.start_factor,
                        target_factor=target_factor,
                        iteration=info.iterations,
                        residual_norm=info.residual_norm,
                        time=end_time,
                    ),
                )
                continue

            restore_trial()
            if plan is not None:
                plan.close()
            if not isinstance(self.incrementation, step_controls.AutomaticIncrementation):
                reason = info.rejection_reason or "global Newton did not converge"
                self._fail(reporter, info,
                           f"fixed creep increment did not converge; last rejection: {reason}")
                return self.solution
            consecutive_cutbacks += 1
            proposed_size = self.incrementation.after_failure(
                target_factor - accepted_factor
            )
            self.next_increment_size = proposed_size
            if (
                consecutive_cutbacks > self.incrementation.max_cutbacks
                or proposed_size < self.incrementation.minimum
            ):
                limit = (
                    f"required normalized increment {proposed_size:g} is below "
                    f"minimum {self.incrementation.minimum:g}"
                    if proposed_size < self.incrementation.minimum
                    else f"cutback count exceeded {self.incrementation.max_cutbacks}"
                )
                self._fail(
                    reporter,
                    info,
                    f"automatic creep incrementation stopped: {limit}; "
                    f"last rejection: {info.rejection_reason or 'global Newton did not converge'}",
                )
                return self.solution
            self._emit(
                reporter,
                SolveEvent(
                    "increment_cutback",
                    self.name,
                    step_number=self.step_number,
                    increment=increment,
                    attempt=attempt,
                    start_factor=accepted_factor,
                    target_factor=target_factor,
                    iteration=info.iterations,
                    residual_norm=info.residual_norm,
                    next_increment=proposed_size,
                    message=info.rejection_reason or "global Newton did not converge",
                    time=end_time,
                ),
            )

        self._update_solve_info()
        self._emit(
            reporter,
            SolveEvent(
                "step_completed" if self.accepted_time >= self.duration else "step_paused",
                self.name,
                step_number=self.step_number,
                increment=len(self.accepted_increments),
                attempt=len(self.attempted_increments),
                target_factor=self.accepted_factor,
                time=self.accepted_time,
            ),
        )
        return self.solution

    def _creep_strain_error_estimate(
        self,
        stress_start,
        stress_end,
        *,
        time_start: float,
        time_end: float,
        temperature_start=None,
        temperature_end=None,
    ) -> float:
        """Return the maximum endpoint-rate integration error indicator.

        The default is ``abs(rate_end - rate_start) * dt``. For analytically
        weighted power laws, compare the two stress/temperature states at
        the same clock and integrate the temporal weight exactly. This
        removes the artificial singularity of a negative power at t=0.
        """

        old = np.asarray(stress_start, dtype=float).reshape((-1, 3, 3))
        new = np.asarray(stress_end, dtype=float).reshape((-1, 3, 3))
        if old.shape != new.shape:
            raise ValueError("Creep endpoint stress layouts do not match.")
        start_temperatures = (
            None
            if temperature_start is None
            else np.asarray(temperature_start, dtype=float).reshape(-1)
        )
        end_temperatures = (
            None
            if temperature_end is None
            else np.asarray(temperature_end, dtype=float).reshape(-1)
        )
        if (start_temperatures is None) != (end_temperatures is None):
            raise ValueError("Creep endpoint temperature modes do not match.")
        if start_temperatures is not None and (
            len(start_temperatures) != len(old) or len(end_temperatures) != len(old)
        ):
            raise ValueError("Creep endpoint temperature layouts do not match.")

        points_per_cell = len(self.state.stress.points)
        cell_map = self.state.domain.topology.index_map(
            self.state.domain.topology.dim
        )
        owned_points = int(cell_map.size_local) * points_per_cell
        local_maximum = 0.0
        for index in range(owned_points):
            selected_material = (
                self.material.material_for_point(
                    index,
                    points_per_cell=points_per_cell,
                )
                if isinstance(self.material, QuadratureMaterialMap)
                else self.material
            )
            creep_material = (selected_material.creep
                              if isinstance(selected_material, CreepPlasticityMaterial)
                              else selected_material)
            active_duration = creep_material.active_duration(time_start, time_end)
            if active_duration == 0.0:
                continue
            rate_start_time = max(time_start, creep_material.activation_time)
            if creep_material.time_integration == "integrated":
                active_duration = creep_material._flow_duration(
                    creep_material.creep, time_start, time_end
                )
                rate_start_time = time_end
            start_temperature = (
                None
                if start_temperatures is None
                else float(start_temperatures[index])
            )
            end_temperature = (
                None
                if end_temperatures is None
                else float(end_temperatures[index])
            )
            rate_start = self._equivalent_creep_rate(
                selected_material,
                von_mises(old[index]),
                rate_start_time,
                start_temperature,
            )
            rate_end = self._equivalent_creep_rate(
                selected_material,
                von_mises(new[index]),
                time_end,
                end_temperature,
            )
            local_maximum = max(
                local_maximum,
                abs(rate_end - rate_start) * active_duration,
            )
        return float(
            self.state.domain.comm.allreduce(local_maximum, op=MPI.MAX)
        )

    @staticmethod
    def _equivalent_creep_rate(material, stress, time, temperature) -> float:
        if isinstance(material, CreepPlasticityMaterial):
            material = material.creep
        if material.temperature_dependence is None:
            return material.creep.equivalent_rate(stress, time)
        return material.temperature_dependence.equivalent_rate(
            stress,
            time,
            temperature=temperature,
        )

    def _solve_increment(
        self, **kwargs,
    ) -> CreepIncrementInfo:
        if self._heat_coupling is not None:
            return self._heat_coupling.solve_increment(**kwargs)
        return self._solve_mechanical_increment(**kwargs)

    def _solve_mechanical_increment(
        self,
        *,
        increment: int,
        attempt: int,
        start_factor: float,
        target_factor: float,
        start_time: float,
        end_time: float,
        reporter,
        shared_plan=None,
    ) -> CreepIncrementInfo:
        # Search on the affine space of this increment's prescribed values.
        # Otherwise the lifted RHS at an old (inadmissible) displacement can
        # nearly cancel, while enforcing the new boundary produces a larger
        # free residual. A valid Newton correction then looks non-descending
        # and backtracking rejects every step. The caller already owns the
        # accepted displacement/state snapshot and restores it on failure.
        origin = self.solution.x.array.copy()
        elastic_origin = None
        if self._increment_field is not None:
            # Freeze the subtraction once per accepted-state trial. Newton
            # then works on a small displacement increment, rather than
            # repeatedly subtracting two large accumulated strain tensors.
            elastic_origin = (
                self.state.evaluate_strain(self._strain_evaluator)
                - self.state.creep_strain.values
            )
        self._free = _newton.constrain(self.solution, self.bcs, self.solver_options)
        if self._increment_field is not None:
            self._increment_field.x.array[:] = self.solution.x.array - origin
            self._increment_field.x.scatter_forward()

        def update_response():
            if elastic_origin is not None:
                return self.state.update(
                    None, self.material, time_start=start_time, time_end=end_time,
                    elastic_trial_values=elastic_origin + self.state.evaluate_strain(
                        self._increment_strain_evaluator),
                )
            return self.state.update(
                self.state.evaluate_strain(self._strain_evaluator), self.material,
                time_start=start_time, time_end=end_time,
                temperature_values=self._temperature_values(),
            )

        def assign_trial(base, direction, alpha):
            if self._increment_field is None:
                self._assign_trial(base, direction, alpha)
                return
            self._increment_field.x.array[:] = base
            self._increment_field.x.array[:len(direction)] += alpha * direction
            self._increment_field.x.scatter_forward()
            self.solution.x.array[:] = origin + self._increment_field.x.array
            self.solution.x.scatter_forward()
        default_update_info = {
            "creeping_points": 0,
            "maximum_creep_increment": 0.0,
            "maximum_local_iterations": 0,
            "minimum_temperature": None,
            "maximum_temperature": None,
        }
        latest_update = dict(default_update_info)

        def evaluate():
            nonlocal latest_update
            try:
                latest_update = update_response()
            except RuntimeError as exc:
                return NewtonEvaluationRejection(latest_update, str(exc))
            rhs, norm = self._correction_rhs()
            return NewtonEvaluation(latest_update, rhs, norm)

        def correct(evaluation, _iteration):
            nonlocal latest_update
            latest_update = evaluation.payload
            if self._free is None and plan is None:
                direction, reason = self._petsc_direction(evaluation)
            else:
                direction, reason = _newton.correction_direction(
                    self.tangent_form, self.bcs, evaluation.residual, self.solver_options,
                    self._free, plan=plan)
            if reason:
                return NewtonCorrection(False, step_length=0., rejection_reason=reason)
            iterate = self.solution if self._increment_field is None else self._increment_field
            base = iterate.x.array.copy()
            alpha, accepted_trial = self._line_search(
                base,
                direction,
                evaluation.residual_norm,
                assign_trial=assign_trial,
                update_response=update_response,
            )
            return NewtonCorrection(
                alpha > 0.0,
                step_length=alpha,
                next_evaluation=accepted_trial,
                rejection_reason=(
                    None
                    if alpha > 0.0
                    else "line search could not reduce the residual"
                ),
            )

        def report_iteration(iteration_number, residual_norm, step_length):
            self._emit(
                reporter,
                SolveEvent(
                    "iteration",
                    self.name,
                    step_number=self.step_number,
                    increment=increment,
                    attempt=attempt,
                    start_factor=start_factor,
                    target_factor=target_factor,
                    iteration=iteration_number,
                    residual_norm=residual_norm,
                    step_length=step_length,
                    time=end_time,
                ),
            )

        with _newton.correction_plan(self.solver_options, shared_plan) as plan:
            outcome = run_newton_attempt(
                self.solver_options,
                evaluate=evaluate,
                correct=correct,
                release=_newton.release,
                on_iteration=report_iteration,
            )
        update_info = outcome.payload or default_update_info
        rejection_reason = outcome.rejection_reason
        if rejection_reason == "maximum nonlinear iterations reached":
            rejection_reason = "global Newton iteration limit reached"
        return CreepIncrementInfo(
            increment=increment,
            attempt=attempt,
            start_factor=start_factor,
            end_factor=target_factor,
            start_time=start_time,
            end_time=end_time,
            converged=outcome.converged,
            iterations=outcome.iterations,
            initial_residual_norm=outcome.initial_residual_norm,
            residual_norm=outcome.residual_norm,
            creeping_points=int(update_info["creeping_points"]),
            maximum_creep_increment=float(update_info["maximum_creep_increment"]),
            maximum_plastic_increment=float(update_info.get("maximum_plastic_increment", 0.0)),
            creep_strain_error_estimate=0.0,
            maximum_local_iterations=int(update_info["maximum_local_iterations"]),
            minimum_temperature=update_info["minimum_temperature"],
            maximum_temperature=update_info["maximum_temperature"],
            rejection_reason=rejection_reason,
        )

    def _petsc_direction(self, evaluation):
        """Reuse the matrix graph and KSP, never a failed factorization."""
        if self._mechanical_matrix is None:
            self._mechanical_matrix = fem_petsc.assemble_matrix(self.tangent_form, bcs=self.bcs)
        else:
            self._mechanical_matrix.zeroEntries()
            fem_petsc.assemble_matrix(self._mechanical_matrix, self.tangent_form, bcs=self.bcs)
        tangent = self._mechanical_matrix
        correction = None
        try:
            tangent.assemble()
            correction = evaluation.residual.duplicate()
            correction.set(0.0)
            if (self._mechanical_ksp is not None
                    and self._mechanical_solver_options != self.solver_options.linear_solver):
                self._mechanical_ksp.destroy()
                self._mechanical_ksp = None
            if self._mechanical_ksp is None:
                self._mechanical_ksp = create_ksp(tangent.comm, self.solver_options.linear_solver)
                self._mechanical_solver_options = self.solver_options.linear_solver
            linear_info = solve_matrix_system(
                tangent,
                evaluation.residual,
                correction,
                self.solver_options.linear_solver,
                ksp=self._mechanical_ksp,
                raise_on_failure=False,
            )
            if not linear_info.converged:
                # A failed factorization cannot serve the next cutback.
                self._mechanical_ksp.destroy()
                self._mechanical_ksp = None
                return None, f"linear correction failed: KSP reason {linear_info.converged_reason}"
            return correction.array_r.copy(), None
        finally:
            if correction is not None:
                correction.destroy()

    def _line_search(
        self,
        base,
        direction,
        base_norm: float,
        *,
        assign_trial,
        update_response,
    ) -> tuple[float, NewtonEvaluation | None]:
        options = self.solver_options
        alpha = 1.0
        if options.line_search in {None, "basic"}:
            assign_trial(base, direction, alpha)
            return alpha, None
        while alpha + 1.0e-15 >= options.minimum_step_length:
            assign_trial(base, direction, alpha)
            try:
                update_info = update_response()
            except RuntimeError:
                alpha *= options.line_search_reduction
                continue
            rhs, trial_norm = self._correction_rhs()
            if np.isfinite(trial_norm) and trial_norm < base_norm:
                return alpha, NewtonEvaluation(update_info, rhs, trial_norm)
            _newton.release(rhs)
            alpha *= options.line_search_reduction
        assign_trial(base, direction, 0.0)
        self.state.rollback()
        return 0.0, None

    def _assign_trial(self, base, direction, alpha: float) -> None:
        self.solution.x.array[:] = base
        self.solution.x.array[: len(direction)] += alpha * direction
        self.solution.x.scatter_forward()

    def _correction_rhs(self):
        return _newton.correction_rhs(
            self.residual_form, self.tangent_form, self.bcs, self.solution, self._free)

    def _apply_loading(self, physical_time: float) -> None:
        validate_temperature_time_unit(self.temperature, self.time_unit)
        if self.temperature is not None and hasattr(self.temperature, "apply"):
            self.temperature.apply(physical_time)
        value = self.amplitude(physical_time)
        self.load_factor.value = default_scalar_type(value)
        _scale_prescribed_values(self.prescribed_values, value)
        for constraint in self.time_dependent_constraints:
            constraint.update(physical_time)

    def _temperature_values(self):
        if self.temperature is None:
            return None
        selected = getattr(self.temperature, "value", self.temperature)
        if hasattr(selected, "function_space"):
            return self.state.evaluate_scalar(selected)
        scalar = np.asarray(selected, dtype=float)
        if scalar.size != 1:
            raise ValueError(
                "Creep temperature must be a scalar or scalar finite-element field."
            )
        value = float(scalar.reshape(-1)[0])
        return np.full(len(self.state.stress.values), value, dtype=float)

    def _temperature_summary(self) -> dict[str, object] | None:
        values = self._temperature_values()
        if values is None:
            return None
        canonical = np.ascontiguousarray(values, dtype=np.float64)
        selected = getattr(self.temperature, "value", self.temperature)
        result = {
            "kind": (
                "finite_element_field"
                if hasattr(selected, "function_space")
                else "constant"
            ),
            "unit": "K",
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "quadrature_value_count": int(canonical.size),
            "quadrature_values_sha256": sha256(canonical.tobytes()).hexdigest(),
            "field_name": getattr(selected, "name", None),
        }
        if hasattr(self.temperature, "scientific_identity"):
            result["history"] = self.temperature.scientific_identity()
            result["active_time"] = getattr(self.temperature, "active_time", None)
        return result

    def _elastic_strain_energy(self) -> float:
        strains = self.state.evaluate_strain(self._strain_evaluator)
        creep_strains = self.state.creep_strain.values
        plastic_strains = (
            self.state.plastic_fields["plastic_strain"].values
            if hasattr(self.state, "plastic_fields") else np.zeros_like(creep_strains)
        )
        temperatures = self._temperature_values()
        elastic_strains = np.empty_like(creep_strains)
        points_per_cell = len(self.state.stress.points)
        for index, strain in enumerate(strains):
            selected_material = (
                self.material.material_for_point(
                    index, points_per_cell=points_per_cell
                )
                if isinstance(self.material, QuadratureMaterialMap)
                else self.material
            )
            temperature = (
                None if temperatures is None else float(temperatures[index])
            )
            elastic_strains[index] = (
                strain
                - creep_strains[index]
                - plastic_strains[index]
                - selected_material.thermal_strain(temperature)
            )
        return 0.5 * self._integrate_energy(elastic_strains, stress_contraction=True)

    def _integrate_energy(self, values, *, stress_contraction=False) -> float:
        """Reuse scratch coefficients/forms, never accepted values or geometry.

        A step owns a fixed quadrature layout and stress Function. Assignment
        overwrites every scratch value; assembly reads current stress and mesh
        coordinates. Scratch storage is neither history nor checkpoint state.
        """
        cached = self._energy_integrals.get(stress_contraction)
        if cached is None:
            scratch = QuadratureField.create(
                self.state.domain,
                name="energy_scratch",
                degree=self.state.degree,
                value_shape=(3, 3) if stress_contraction else (),
                scheme=self.state.scheme,
            )
            density = (
                ufl.inner(self.state.stress.function, scratch.function)
                if stress_contraction else scratch.function
            )
            weight = _axisymmetric.integration_weight(self.solution, self.study)
            integral = compile_integral(weight * density * self.state.measure, self.solution.function_space)
            cached = (scratch, integral)
            self._energy_integrals[stress_contraction] = cached
        scratch, integral = cached
        scratch.assign(values)
        local = fem.assemble_scalar(integral)
        return float(self.state.domain.comm.allreduce(local))

    def _record_energy(
        self,
        time: float,
        old_state,
        *,
        previous_displacement,
        start_time: float,
        start_reaction_values,
    ) -> None:
        elastic = self._elastic_strain_energy()

        dissipation_increment = self._integrate_energy(
            self.state.creep_strain.values - np.asarray(old_state["creep_strain"]),
            stress_contraction=True,
        )
        cumulative = dissipation_increment
        if self.energy_history:
            cumulative += self.energy_history[-1].creep_dissipation
        load_amplitude = float(self.amplitude(time))
        previous_amplitude = float(self.amplitude(start_time))
        natural_increment = self._natural_load_work_increment(
            previous_displacement,
            previous_amplitude=previous_amplitude,
            current_amplitude=load_amplitude,
        )
        current_reaction_values = self.reaction_field().x.array.copy()
        generalized = self._generalized_reaction(current_reaction_values)
        prescribed_increment = self._prescribed_motion_work_increment(
            previous_displacement,
            start_reaction_values=start_reaction_values,
            current_reaction_values=current_reaction_values,
        )
        previous_natural = 0.0
        previous_prescribed = 0.0
        if self.energy_history:
            previous = self.energy_history[-1]
            previous_natural = float(previous.natural_load_work or 0.0)
            previous_prescribed = float(previous.prescribed_motion_work or 0.0)
        natural_work = (
            None
            if natural_increment is None
            else previous_natural + natural_increment
        )
        prescribed_work = (
            None
            if prescribed_increment is None
            else previous_prescribed + prescribed_increment
        )
        channels = [
            value for value in (natural_work, prescribed_work) if value is not None
        ]
        external_work = sum(channels) if channels else None
        plastic_energy = {}
        for key, values in getattr(self.state, "plastic_energy_increments", {}).items():
            increment_value = self._integrate_energy(values)
            previous_value = getattr(self.energy_history[-1], key) if self.energy_history else 0.0
            plastic_energy[key] = previous_value + increment_value
        internal_energy = elastic + cumulative + plastic_energy.get("plastic_work", 0.0)
        initial_elastic = (
            self.energy_history[0].initial_elastic_strain_energy
            if self.energy_history else self._initial_elastic_energy
        )
        mechanical_residual = (
            None
            if external_work is None or initial_elastic is None
            else external_work + initial_elastic - internal_energy
        )
        self.energy_history.append(
            CreepEnergyFrame(
                time=float(time),
                load_amplitude=load_amplitude,
                elastic_strain_energy=elastic,
                creep_dissipation_increment=dissipation_increment,
                creep_dissipation=cumulative,
                internal_energy=internal_energy,
                generalized_reaction=generalized,
                natural_load_work=natural_work,
                prescribed_motion_work=prescribed_work,
                external_work=external_work,
                mechanical_energy_residual=mechanical_residual,
                initial_elastic_strain_energy=initial_elastic,
                **plastic_energy,
            )
        )

    def _natural_load_work_increment(
        self,
        previous_displacement,
        *,
        previous_amplitude: float,
        current_amplitude: float,
    ) -> float | None:
        if self.external_force is None:
            return None
        vector = compiled_reaction_field(
            self._load_form, self.solution, name="applied_load").x.array
        index_map = self.solution.function_space.dofmap.index_map
        owned = int(index_map.size_local) * int(
            self.solution.function_space.dofmap.index_map_bs
        )
        delta = self.solution.x.array[:owned] - np.asarray(
            previous_displacement
        )[:owned]
        local = float(np.vdot(vector[:owned], delta).real)
        unit_work = float(self.state.domain.comm.allreduce(local))
        return 0.5 * (previous_amplitude + current_amplitude) * unit_work

    def _prescribed_motion_work_increment(
        self,
        previous_displacement,
        *,
        start_reaction_values,
        current_reaction_values,
    ) -> float | None:
        active = [
            bc
            for _constant, target, bc in self.prescribed_values
            if np.any(np.abs(target) > 0.0)
        ]
        if not active:
            return None
        previous = np.asarray(previous_displacement, dtype=float)
        start_reaction = np.asarray(start_reaction_values, dtype=float)
        current_reaction = np.asarray(current_reaction_values, dtype=float)
        local = 0.0
        visited: set[int] = set()
        for bc in active:
            dofs, owned = bc.dof_indices()
            for dof in np.asarray(dofs[:owned], dtype=np.int32):
                index = int(dof)
                if index in visited:
                    continue
                visited.add(index)
                delta = float(self.solution.x.array[index] - previous[index])
                local += 0.5 * (
                    float(start_reaction[index]) + float(current_reaction[index])
                ) * delta
        return float(self.state.domain.comm.allreduce(local))

    def _generalized_reaction(self, reaction_values=None) -> float | None:
        active = [
            (target, bc)
            for _constant, target, bc in self.prescribed_values
            if np.any(np.abs(target) > 0.0)
        ]
        if not active:
            return None
        reaction = (
            self.reaction_field().x.array
            if reaction_values is None
            else np.asarray(reaction_values, dtype=float)
        )
        generalized = 0.0
        for target, bc in active:
            dofs, owned = bc.dof_indices()
            selected = np.asarray(dofs[:owned], dtype=np.int32)
            scale = float(np.asarray(target).reshape(-1)[0])
            generalized += float(np.sum(reaction[selected])) * scale
        return float(self.state.domain.comm.allreduce(generalized))

    def reaction_field(self, *, name: str = "RF"):
        return compiled_reaction_field(self.residual_form, self.solution, name=name)

    def save_checkpoint(self, path, *, portable: bool | None = None) -> Path:
        validate_temperature_time_unit(self.temperature, self.time_unit)
        self._validate_point_history()
        comm = self.solution.function_space.mesh.comm
        selected_portable = comm.size != 1 if portable is None else bool(portable)
        if selected_portable and self._heat_coupling is not None:
            raise ValueError("Coupled creep heat currently requires a serial layout checkpoint.")
        if selected_portable:
            return self._save_portable_checkpoint(path)
        if comm.size != 1:
            raise ValueError("Distributed creep checkpoints must use portable=True.")
        selected = Path(path)
        if selected.suffix != ".npz":
            selected = selected.with_suffix(".npz")
        selected.parent.mkdir(parents=True, exist_ok=True)
        state = self.state.snapshot()
        identity = self._checkpoint_identity()
        from ..checkpointing import atomic_savez

        atomic_savez(
            selected,
            schema="agentfem.implicit-creep-checkpoint.v1",
            step_identity=json.dumps(identity, sort_keys=True),
            displacement=self.solution.x.array,
            accepted_time=self.accepted_time,
            **state,
            accepted_increments=json.dumps(
                [item.as_dict() for item in self.accepted_increments]
            ),
            attempted_increments=json.dumps(
                [item.as_dict() for item in self.attempted_increments]
            ),
            execution_events=json.dumps(
                [event.as_dict() for event in self.execution_events]
            ),
            energy_history=json.dumps(
                [frame.as_dict() for frame in self.energy_history]
            ),
            next_increment_size=(
                np.nan if self.next_increment_size is None else self.next_increment_size
            ),
            material_point_history=json.dumps(None if self._point_history is None else self._point_history.payload()),
            **({} if self._heat_coupling is None else self._heat_coupling.checkpoint_payload()),
        )
        from ..results import CheckpointRecord

        record = CheckpointRecord(
            name=f"{self.name}_{self.accepted_time:g}",
            path=selected,
            schema="agentfem.implicit-creep-checkpoint.v1",
            step_name=self.name,
            coordinate_name="time",
            coordinate_value=self.accepted_time,
            portable=False,
            metadata={
                "reason": "serial dof and quadrature layout checkpoint",
                "state_variables": ("U", *(value.function.name for value in self.state.transaction.committed.values())),
                "identity": identity,
            },
        )
        record.write_manifest()
        self.checkpoints.append(record)
        return selected

    def load_checkpoint(self, path) -> None:
        """Restore the whole accepted Step or leave every live component intact."""
        validate_temperature_time_unit(self.temperature, self.time_unit)
        self._validate_point_history()
        displacement = self.solution.x.array.copy()
        committed = self.state.snapshot()
        trial = {key: value.values.copy() for key, value in self.state.transaction.trial.items()}
        stress = self.state.stress.values.copy()
        tangent = self.state.tangent.values.copy()
        old_time = self.accepted_time
        old_size = self.next_increment_size
        old_info = self.last_solve_info
        heat_snapshot = None if self._heat_coupling is None else self._heat_coupling.snapshot(full=True)
        old_point_frames = None if self._point_history is None else list(self._point_history.frames)
        ledgers = {
            name: list(getattr(self, name))
            for name in ("accepted_increments", "attempted_increments",
                         "execution_events", "energy_history")
        }
        try:
            self._load_checkpoint_payload(path)
        except BaseException:
            self.solution.x.array[:] = displacement
            self.solution.x.scatter_forward()
            self.state.restore(committed)
            for key, value in self.state.transaction.trial.items():
                value.assign(trial[key])
            self.state.stress.assign(stress)
            self.state.tangent.assign(tangent)
            self.accepted_time = old_time
            self.next_increment_size = old_size
            self.last_solve_info = old_info
            if self._heat_coupling is not None:
                self._heat_coupling.restore(heat_snapshot)
            if self._point_history is not None:
                self._point_history.frames = old_point_frames
            for name, values in ledgers.items():
                getattr(self, name)[:] = values
            self._apply_loading(old_time)
            raise

    def _load_checkpoint_payload(self, path) -> None:
        selected = Path(path)
        manifest = (
            selected
            if selected.name.endswith(".checkpoint.json")
            else selected.with_suffix("").with_name(
                selected.with_suffix("").name + ".checkpoint.json"
            )
        )
        if manifest.is_file():
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if payload.get("schema") == "agentfem.implicit-creep-checkpoint.v2":
                if self._heat_coupling is not None:
                    raise ValueError("Coupled creep heat cannot load a portable creep-only checkpoint.")
                self._load_portable_checkpoint(manifest, payload)
                return
        if self.solution.function_space.mesh.comm.size != 1:
            raise ValueError(
                "This legacy creep checkpoint is partition-bound; use a v2 "
                "portable checkpoint for distributed restart."
            )
        with np.load(path, allow_pickle=False) as data:
            if str(data["schema"]) != "agentfem.implicit-creep-checkpoint.v1":
                raise ValueError("Unsupported implicit creep checkpoint schema.")
            stored_identity = json.loads(str(data["step_identity"]))
            # Older v1 files mixed the active temperature sample/time with
            # full history identity. Active samples are restart state, not
            # compatibility: a fresh receiver starts at a different time.
            old_temperature = stored_identity.get("temperature")
            if isinstance(old_temperature, dict) and "history" in old_temperature:
                stored_identity["temperature"] = {
                    "kind": "accepted_temperature_history", "history": old_temperature["history"]}
            current_identity = json.loads(
                json.dumps(self._checkpoint_identity(), sort_keys=True)
            )
            if stored_identity != current_identity:
                if stored_identity.get("temperature") != current_identity.get(
                    "temperature"
                ):
                    raise ValueError(
                        "Creep checkpoint temperature field identity differs."
                    )
                raise ValueError(
                    "Creep checkpoint material, duration, increment control, "
                    "quadrature state, history identity, or mesh/function layout differs."
                )
            displacement = np.asarray(data["displacement"])
            if displacement.size != self.solution.x.array.size:
                raise ValueError("Creep checkpoint displacement layout does not match.")
            if not np.all(np.isfinite(displacement)) or np.iscomplexobj(displacement):
                raise ValueError("Creep checkpoint displacement must be real and finite.")
            accepted_time = float(data["accepted_time"])
            if not np.isfinite(accepted_time) or not 0.0 <= accepted_time <= self.duration:
                raise ValueError("Creep checkpoint time is outside the Step.")
            for key, selected_field in self.state.transaction.committed.items():
                values = data[key]
                if (np.iscomplexobj(values) or not np.all(np.isfinite(values))
                        or values.shape != selected_field.values.shape):
                    raise ValueError(f"Creep checkpoint {key} has invalid values or layout.")
            if np.any(data["equivalent_creep_strain"] < 0.0):
                raise ValueError("Creep checkpoint equivalent strain must be nonnegative.")
            self.solution.x.array[:] = displacement
            self.solution.x.scatter_forward()
            self.state.restore({key: data[key] for key in self.state.transaction.names})
            self.accepted_time = accepted_time
            self.accepted_increments[:] = [
                CreepIncrementInfo.from_dict(item)
                for item in json.loads(str(data["accepted_increments"]))
            ]
            self.attempted_increments[:] = [
                CreepIncrementInfo.from_dict(item)
                for item in json.loads(str(data["attempted_increments"]))
            ]
            self.execution_events[:] = [
                SolveEvent.from_dict(item)
                for item in json.loads(str(data["execution_events"]))
            ]
            self.energy_history[:] = [
                CreepEnergyFrame.from_dict(item)
                for item in json.loads(str(data["energy_history"]))
            ]
            self._restore_point_history(json.loads(str(data["material_point_history"]))
                                        if "material_point_history" in data else None)
            if self._heat_coupling is not None:
                self._heat_coupling.load_payload(data, accepted_time)
            selected_size = float(data["next_increment_size"])
            self.next_increment_size = selected_size if np.isfinite(selected_size) else None
            self._apply_loading(self.accepted_time)
            self.last_solve_info = CreepPathInfo(
                tuple(self.accepted_increments),
                tuple(self.attempted_increments),
                self.duration,
                self.incrementation,
            )
            self.state.refresh_response(
                self.state.evaluate_strain(self._strain_evaluator),
                self.material,
                temperature_values=self._temperature_values(),
            )

    def _save_portable_checkpoint(self, path) -> Path:
        from ..checkpointing import (
            atomic_write_text,
            checkpoint_file_record,
            save_portable_state_bundle,
        )

        selected = Path(path)
        if selected.suffix:
            selected = selected.with_suffix("")
        manifest = selected.with_name(selected.name + ".checkpoint.json")
        bundle = save_portable_state_bundle(manifest, state={"U": self.solution})
        quadrature = self.state.save(
            manifest.with_name(f"{selected.name}.{bundle['generation']}.quadrature"),
            material=self.material,
        )
        payload = {
            "schema": "agentfem.implicit-creep-checkpoint.v2",
            "step_identity": self._portable_checkpoint_identity(),
            "coordinate": float(self.accepted_time),
            "nodal_state": bundle["record"],
            "nodal_identity": bundle["identities"],
            "quadrature_state": checkpoint_file_record(quadrature),
            "accepted_increments": [item.as_dict() for item in self.accepted_increments],
            "attempted_increments": [item.as_dict() for item in self.attempted_increments],
            "execution_events": [item.as_dict() for item in self.execution_events],
            "energy_history": [item.as_dict() for item in self.energy_history],
            "next_increment_size": self.next_increment_size,
            "checkpoint_capabilities": self.checkpoint_capabilities().summary(),
            "material_point_history": None if self._point_history is None else self._point_history.payload(),
        }
        comm = self.solution.function_space.mesh.comm
        error = None
        if comm.rank == 0:
            try:
                atomic_write_text(
                    manifest, json.dumps(payload, indent=2, sort_keys=True) + "\n"
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(f"Creep checkpoint manifest write failed: {error}")
        comm.barrier()
        from ..results import CheckpointRecord

        self.checkpoints.append(
            CheckpointRecord(
                name=f"{self.name}_{self.accepted_time:g}",
                path=manifest,
                schema="agentfem.implicit-creep-checkpoint.v2",
                step_name=self.name,
                coordinate_name="time",
                coordinate_value=self.accepted_time,
                portable=True,
                metadata={"state_variables": ("U", *(value.function.name for value in self.state.transaction.committed.values()))},
            )
        )
        return manifest

    def _load_portable_checkpoint(self, manifest: Path, payload: dict) -> None:
        from ..checkpointing import (
            load_portable_state_bundle,
            validate_checkpoint_record,
        )

        current = json.loads(
            json.dumps(self._portable_checkpoint_identity(), sort_keys=True)
        )
        if payload.get("step_identity") != current:
            raise ValueError("Portable creep checkpoint scientific identity differs.")
        accepted_time = float(payload["coordinate"])
        if not np.isfinite(accepted_time) or not 0.0 <= accepted_time <= self.duration:
            raise ValueError("Portable creep checkpoint time is outside the Step.")
        load_portable_state_bundle(
            manifest,
            state={"U": self.solution},
            record=payload["nodal_state"],
            identities=payload["nodal_identity"],
        )
        self.state.load(
            validate_checkpoint_record(manifest.parent, payload["quadrature_state"]),
            material=self.material,
        )
        self.accepted_time = accepted_time
        self.accepted_increments[:] = [
            CreepIncrementInfo.from_dict(item) for item in payload["accepted_increments"]
        ]
        self.attempted_increments[:] = [
            CreepIncrementInfo.from_dict(item) for item in payload["attempted_increments"]
        ]
        self.execution_events[:] = [
            SolveEvent.from_dict(item) for item in payload["execution_events"]
        ]
        self.energy_history[:] = [
            CreepEnergyFrame.from_dict(item) for item in payload["energy_history"]
        ]
        self._restore_point_history(payload.get("material_point_history"))
        self.next_increment_size = payload.get("next_increment_size")
        self._apply_loading(self.accepted_time)
        self.last_solve_info = CreepPathInfo(
            tuple(self.accepted_increments),
            tuple(self.attempted_increments),
            self.duration,
            self.incrementation,
        )
        self.state.refresh_response(
            self.state.evaluate_strain(self._strain_evaluator),
            self.material,
            temperature_values=self._temperature_values(),
        )

    def _kinematic_identity(self):
        # Earlier checkpoints were either 3D or axisymmetric. Preserve
        # those identities while distinguishing a 2D plane with the same DOFs.
        if getattr(self.study, "assumption", None) == "plane_strain":
            return {"assumption": "plane_strain"}
        return {}

    def _portable_checkpoint_identity(self) -> dict[str, object]:
        from ..checkpointing import function_portable_identity

        return {
            **self._kinematic_identity(),
            **({} if self.time_unit is None else {"physical_time_unit": self.time_unit}),
            **self._point_selection_identity(),
            "step_name": self.name,
            "procedure": self.procedure.summary(),
            "duration": self.duration,
            "material": self.material.as_dict(),
            "amplitude": self.amplitude.summary(),
            "incrementation": self.incrementation.summary(),
            "creep_strain_error_tolerance": self.creep_strain_error_tolerance,
            "solution": function_portable_identity(self.solution),
            "quadrature": self.state.summary()["transaction"],
            "temperature": self._portable_temperature_summary(),
        }

    def _portable_temperature_summary(self) -> dict[str, object] | None:
        if self._heat_coupling is not None:
            return self._heat_coupling.identity
        if hasattr(self.temperature, "portable_identity"):
            return self.temperature.portable_identity()
        if hasattr(self.temperature, "scientific_identity"):
            return self.temperature.scientific_identity()
        selected = getattr(self.temperature, "value", self.temperature)
        if selected is None:
            return None
        if hasattr(selected, "function_space"):
            from ..checkpointing import function_portable_identity

            return {
                "kind": "finite_element_field",
                "unit": "K",
                "field_name": getattr(selected, "name", None),
                "identity": function_portable_identity(selected),
            }
        scalar = np.asarray(selected, dtype=float)
        return {"kind": "constant", "unit": "K", "value": scalar.tolist()}

    def _checkpoint_identity(self) -> dict[str, object]:
        from ..checkpointing import function_partition_identity

        return {
            **self._kinematic_identity(),
            **({} if self.time_unit is None else {"physical_time_unit": self.time_unit}),
            **self._point_selection_identity(),
            "step_name": self.name,
            "procedure": self.procedure.summary(),
            "duration": self.duration,
            "material": self.material.as_dict(),
            "amplitude": self.amplitude.summary(),
            "incrementation": self.incrementation.summary(),
            "creep_strain_error_tolerance": self.creep_strain_error_tolerance,
            "solution": function_partition_identity(self.solution),
            "creep_strain": function_partition_identity(
                self.state.creep_strain.function
            ),
            "equivalent_creep_strain": function_partition_identity(
                self.state.equivalent_creep_strain.function
            ),
            "temperature": (
                self._heat_coupling.identity if self._heat_coupling is not None else
                {"kind": "accepted_temperature_history", "history": self.temperature.scientific_identity()}
                if hasattr(self.temperature, "scientific_identity") else self._temperature_summary()
            ),
        }

    def solve_result(
        self,
        *,
        output=None,
        fields=(),
        output_fields=(),
        strict_output: bool = False,
        metadata=None,
    ):
        """Solve and publish creep state through the common result path."""
        from ..results import (
            add_execution_trace,
            complete_result,
            from_solution,
            recover_integration_point_field,
        )

        if fields and output_fields:
            raise ValueError("Pass fields=... or output_fields=..., not both.")
        selected_output_fields = tuple(fields) or tuple(output_fields)

        solution = self.solve() if self.accepted_time < self.duration else self.solution
        if not self.last_solve_info.completed_step:
            raise RuntimeError("Cannot publish an incomplete creep path. Inspect last_solve_info.")
        result = from_solution(
            solution,
            name=self.name,
            unit=None if self.unit_system is None else self.unit_system.length,
            metadata={
                "step": self.summary(),
                "solve": self.last_solve_info.as_dict(),
                "state": self.state.summary(),
            },
        )
        add_execution_trace(result, self.execution_events)
        for name, source, description in (
            ("S", self.state.stress, "Stress at constitutive integration points."),
            ("CE", self.state.creep_strain, "Committed creep strain."),
            (
                "CEEQ",
                self.state.equivalent_creep_strain,
                "Committed equivalent creep strain.",
            ),
            (
                "MISES",
                self.state.equivalent_stress(),
                "Von Mises stress at integration points.",
            ),
        ):
            result.add_field(
                name,
                source.function,
                unit=("1" if name in {"CE", "CEEQ"} else
                      None if self.unit_system is None else self.unit_system.stress),
                location="quadrature_points",
                description=description,
                processing={
                    "source_position": "quadrature_points",
                    "method": "implicit_constitutive_update",
                    "representation": "quadrature_values",
                    "postprocessed": False,
                    "committed": name in {"CE", "CEEQ"},
                },
                sampling=source,
            )
        for source, recovered_name in (
            (self.state.stress, "S_CELL"),
            (self.state.creep_strain, "CE_CELL"),
            (self.state.equivalent_creep_strain, "CEEQ_CELL"),
            (self.state.equivalent_stress(), "MISES_CELL"),
        ):
            recovered = recover_integration_point_field(
                source,
                name=recovered_name,
                unit=("1" if recovered_name in {"CE_CELL", "CEEQ_CELL"} else
                      None if self.unit_system is None else self.unit_system.stress),
            )
            result.add_field(
                recovered.name,
                recovered.field,
                unit=recovered.unit,
                location=recovered.location,
                description=recovered.description,
                processing=recovered.processing,
            )
        for key, source in getattr(self.state, "plastic_fields", {}).items():
            name = source.function.name
            unit = ("1" if key in {"plastic_strain", "equivalent_plastic_strain"}
                    else self.unit_system.stress
                    if key == "backstresses" and self.unit_system is not None else None)
            result.add_field(name, source.function, unit=unit, location="quadrature_points",
                             description=f"Committed {key} in joint creep/plasticity state.",
                             processing={"committed": True, "postprocessed": False}, sampling=source)
            if key != "backstresses":
                recovered = recover_integration_point_field(source, name=name + "_CELL", unit=unit)
                result.add_field(recovered.name, recovered.field, unit=recovered.unit, location=recovered.location,
                                 description=recovered.description, processing=recovered.processing)
        reaction = self.reaction_field()
        result.add_field(
            "RF",
            reaction,
            unit=None if self.unit_system is None else self.unit_system.force,
            description="Full nodal residual for reaction extraction.",
            processing={"method": "assembled_equilibrium_residual"},
        )
        result.add_quantities(
            {
                "analysis_time": self.accepted_time,
                "maximum_equivalent_creep_strain": (
                    self.state.equivalent_creep_strain.global_max()
                ),
                "creeping_integration_points": (
                    self.state.equivalent_creep_strain.global_count_nonzero()
                ),
            },
            units={
                "analysis_time": self.time_unit,
                "maximum_equivalent_creep_strain": "1",
                "creeping_integration_points": "1",
            },
            kind="diagnostic",
        )
        temperature_values = self._temperature_values()
        if temperature_values is not None:
            selected_temperature = getattr(
                self.temperature, "value", self.temperature
            )
            if hasattr(selected_temperature, "function_space"):
                result.add_field(
                    "TEMP",
                    selected_temperature,
                    unit="K",
                    description="Temperature field consumed by Arrhenius creep.",
                    processing={
                        "method": "quadrature_interpolation_for_constitutive_update",
                        "postprocessed": False,
                    },
                )
            result.add_quantities(
                {
                    "minimum_creep_temperature": float(np.min(temperature_values)),
                    "maximum_creep_temperature": float(np.max(temperature_values)),
                },
                units={
                    "minimum_creep_temperature": "K",
                    "maximum_creep_temperature": "K",
                },
                kind="diagnostic",
            )
        if self.accepted_increments:
            times = np.asarray([item.end_time for item in self.accepted_increments])
            increment_histories = {
                "newton_residual": [
                    item.residual_norm for item in self.accepted_increments
                ],
                "increment_size": [
                    item.end_factor - item.start_factor for item in self.accepted_increments
                ],
                "newton_iterations": [
                    item.iterations for item in self.accepted_increments
                ],
                "maximum_creep_increment": [
                    item.maximum_creep_increment for item in self.accepted_increments
                ],
                "creep_strain_error_estimate": [
                    item.creep_strain_error_estimate
                    for item in self.accepted_increments
                ],
                "maximum_local_iterations": [
                    item.maximum_local_iterations for item in self.accepted_increments
                ],
            }
            if isinstance(self.material, CreepPlasticityMaterial):
                increment_histories["maximum_plastic_increment"] = [
                    item.maximum_plastic_increment for item in self.accepted_increments
                ]
            materials = (
                tuple(self.material.materials.values())
                if isinstance(self.material, QuadratureMaterialMap)
                else (self.material,)
            )
            if any(item.requires_temperature for item in materials):
                increment_histories.update(
                    {
                        "minimum_creep_temperature": [
                            item.minimum_temperature for item in self.accepted_increments
                        ],
                        "maximum_creep_temperature": [
                            item.maximum_temperature for item in self.accepted_increments
                        ],
                    }
                )
            result.add_histories(
                times,
                increment_histories,
                units={
                    **{name: "1" for name in increment_histories},
                    "newton_residual": None if self.unit_system is None else self.unit_system.force,
                    "minimum_creep_temperature": "K", "maximum_creep_temperature": "K",
                },
                abscissa_name="time",
                abscissa_unit=self.time_unit,
                descriptions={
                    "newton_residual": "Equilibrium residual at accepted convergence.",
                    "increment_size": "Accepted physical-time increment divided by the step duration.",
                },
            )
        if self.energy_history:
            times = np.asarray([item.time for item in self.energy_history])
            energy_histories = {
                "load_amplitude": [item.load_amplitude for item in self.energy_history],
                "elastic_strain_energy": [
                    item.elastic_strain_energy for item in self.energy_history
                ],
                "creep_dissipation_increment": [
                    item.creep_dissipation_increment for item in self.energy_history
                ],
                "creep_dissipation": [
                    item.creep_dissipation for item in self.energy_history
                ],
                "internal_energy": [
                    item.internal_energy for item in self.energy_history
                ],
            }
            optional_energy_histories = {
                "generalized_reaction": "generalized_reaction",
                "natural_load_work": "natural_load_work",
                "prescribed_motion_work": "prescribed_motion_work",
                "external_work": "external_work",
                "mechanical_energy_residual": "mechanical_energy_residual",
                "initial_elastic_strain_energy": "initial_elastic_strain_energy",
            }
            if isinstance(self.material, CreepPlasticityMaterial):
                for key in ("plastic_work", "plastic_stored_energy", "plastic_dissipation",
                            "plastic_backward_euler_dissipation"):
                    optional_energy_histories[key] = key
            for name, attribute in optional_energy_histories.items():
                values = [getattr(item, attribute) for item in self.energy_history]
                if all(value is not None for value in values):
                    energy_histories[name] = values
            energy_descriptions = {
                "load_amplitude": (
                    "Applied natural-load and prescribed-motion scale."
                ),
                "elastic_strain_energy": (
                    "Stored small-strain elastic energy after thermal, creep "
                    "and any coupled plastic strain removal."
                ),
                "creep_dissipation_increment": (
                    "Accepted creep dissipation in this physical-time increment."
                ),
                "creep_dissipation": "Cumulative nonnegative creep dissipation.",
                "internal_energy": (
                    "Elastic strain energy plus cumulative creep dissipation and plastic work; "
                    "plastic work includes hardening storage and discrete dissipation."
                ),
                "generalized_reaction": (
                    "Reaction dotted with the prescribed displacement target; "
                    "energy conjugate to the dimensionless load amplitude, not nodal force."
                ),
                "natural_load_work": (
                    "Cumulative work of natural loads over the accepted "
                    "displacement path."
                ),
                "prescribed_motion_work": (
                    "Cumulative reaction work of nonzero strong Dirichlet motion."
                ),
                "external_work": (
                    "Sum of available natural-load and prescribed-motion work "
                    "channels."
                ),
                "mechanical_energy_residual": (
                    "Initial elastic energy plus external mechanical work minus elastic energy, creep dissipation "
                    "and plastic work; prescribed thermal/material transfer is excluded."
                ),
                "initial_elastic_strain_energy": "Stored elastic energy at the start of this creep step.",
                "plastic_work": "Cumulative endpoint stress work of accepted plastic strain increments.",
                "plastic_stored_energy": "Accumulated isotropic and kinematic hardening storage change.",
                "plastic_dissipation": "Reference-yield and dynamic-recovery material dissipation.",
                "plastic_backward_euler_dissipation": "Plastic backward-Euler discrete contribution, not material heat.",
            }
            result.add_histories(
                times,
                energy_histories,
                units={name: ("1" if name == "load_amplitude" else
                              None if self.unit_system is None else self.unit_system.energy)
                       for name in energy_histories},
                abscissa_name="time",
                abscissa_unit=self.time_unit,
                descriptions=energy_descriptions,
            )
            result.metadata["mechanical_energy_ledger"] = {
                "energy_origin": (
                    "recorded_step_initial_elastic_energy"
                    if self.energy_history[0].initial_elastic_strain_energy is not None
                    else "unavailable_in_legacy_checkpoint"
                ),
                "internal_energy": (
                    "elastic_strain_energy + creep_dissipation + plastic_work"
                    if isinstance(self.material, CreepPlasticityMaterial)
                    else "elastic_strain_energy + creep_dissipation"
                ),
                "external_work": "natural_load_work + prescribed_motion_work where available",
                "residual": "initial_elastic_strain_energy + external_work - internal_energy",
                "thermal_scope": (
                    "prescribed thermal/material energy transfer is not included; "
                    "the residual is not a full thermo-mechanical conservation error"
                ),
            }
        for checkpoint in self.checkpoints:
            result.add_checkpoint(checkpoint)
        if self._heat_coupling is not None:
            self._heat_coupling.add_result(result)
        if self._point_history is not None:
            for history in self.material_point_histories:
                result.histories[history.name] = history
            result.metadata["material_point_history"] = json.loads(json.dumps(self._point_history.identity))
        return complete_result(
            self,
            result,
            output=output,
            fields=selected_output_fields,
            time=self.accepted_time,
            strict_output=strict_output,
            metadata=metadata,
        )

    def summary(self) -> dict[str, object]:
        return {
            "kind": "implicit_creep_step",
            "equilibrium": _newton.equilibrium_info(self.solver_options),
            "name": self.name,
            "study": None if self.study is None else self.study.summary(),
            "procedure": self.procedure.summary(),
            "material": self.material.as_dict(),
            "state": self.state.summary(),
            "duration": self.duration,
            "accepted_time": self.accepted_time,
            "incrementation": self.incrementation.summary(),
            "creep_strain_error_tolerance": self.creep_strain_error_tolerance,
            "time_unit": self.time_unit,
            "solver": self.solver_options.summary(),
            "amplitude": self.amplitude.summary(),
            "temperature": self._temperature_summary(),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
            "next_increment_size": self.next_increment_size,
            "checkpoint_capabilities": self.checkpoint_capabilities().summary(),
        }

    def _reporter(self):
        return _step_reporter(self.execution_events, self.progress, self.solution, status_file=self.status_file)

    def _update_solve_info(self):
        self.last_solve_info = CreepPathInfo(
            tuple(self.accepted_increments), tuple(self.attempted_increments),
            self.duration, self.incrementation,
        )

    def _emit(self, reporter, event) -> None:
        failure = None
        if reporter is not None:
            try:
                reporter.emit(event) if hasattr(reporter, "emit") else reporter(event)
            except BaseException as exc:
                failure = exc
        # Every rank reaches this boundary before the next collective assembly.
        # Keep the original exception on its rank and reject on peers as well.
        comm = self.state.domain.comm
        if comm.size > 1:
            errors = object_allgather(comm, None if failure is None
                else f"{type(failure).__name__}: {failure}")
            if failure is None and any(error is not None for error in errors):
                failure = RuntimeError(f"Creep progress callback failed on another rank: {errors}")
        if failure is not None:
            self._update_solve_info()
            raise failure

    def _fail(self, reporter, info: CreepIncrementInfo, message: str) -> None:
        self._emit(
            reporter,
            SolveEvent(
                "step_failed",
                self.name,
                step_number=self.step_number,
                increment=info.increment,
                attempt=info.attempt,
                start_factor=info.start_factor,
                target_factor=info.end_factor,
                iteration=info.iterations,
                residual_norm=info.residual_norm,
                message=message,
                time=info.end_time,
            ),
        )
        self._update_solve_info()
        if self.solver_options.error_if_not_converged:
            raise RuntimeError(f"{self.name}: {message}.")


def implicit_creep_step(
    *,
    displacement,
    material,
    duration: float,
    external_force,
    constraints=(),
    study=None,
    incrementation=None,
    solver_options=None,
    quadrature_degree: int | None = None,
    creep_strain_error_tolerance: float | None = None,
    time_unit: str | None = None,
    material_points=(),
    unit_system=None,
    progress=True,
    status_file=None,
    amplitude=None,
    temperature=None,
    heat_fraction=None,
    thermal_constraints=(),
    coupling_options=None,
    name: str = "implicit_creep",
    _experimental_distributed: bool = False,
) -> ImplicitCreepStep:
    """Build 3D, axisymmetric or unit-thickness plane-strain implicit creep."""

    if not isinstance(
        material, (IsotropicCreepMaterial, CreepPlasticityMaterial, QuadratureMaterialMap)
    ):
        raise TypeError(
            "implicit_creep_step requires IsotropicCreepMaterial or "
            "a QuadratureMaterialMap of that family."
        )
    domain = displacement.value.function_space.mesh
    if isinstance(material, QuadratureMaterialMap) and material.domain is not domain:
        raise ValueError("Creep quadrature material map belongs to a different mesh.")
    if domain.comm.size != 1 and not _experimental_distributed:
        raise NotImplementedError(
            "Distributed creep quadrature state and portable restart are "
            "supported, but the custom global Newton equilibrium path has not "
            "yet passed the MPI partition-interface patch test. Run this Step "
            "in serial."
        )
    axisymmetric = _axisymmetric.is_axisymmetric(study)
    element_degree = int(displacement.value.function_space.element.basix_element.degree)
    tensor_cell = str(domain.topology.cell_name()) in {"quadrilateral", "hexahedron"}
    minimum_quadrature = 2 * element_degree if tensor_cell else 2
    thermal_quadrature = 0
    if heat_fraction is not None and hasattr(temperature, "space"):
        thermal_quadrature = 2 * int(temperature.space.element.basix_element.degree)
        minimum_quadrature = max(minimum_quadrature, thermal_quadrature)
    if quadrature_degree is None:
        quadrature_degree = max(2, minimum_quadrature)
    elif thermal_quadrature and quadrature_degree < thermal_quadrature:
        raise ValueError(
            f"Creep heat requires quadrature_degree >= {thermal_quadrature} "
            "to integrate the temperature capacity matrix."
        )
    elif tensor_cell and element_degree >= 2 and quadrature_degree < minimum_quadrature:
        warnings.warn(
            f"Reduced integration on degree-{element_degree} tensor-product creep elements "
            "has no hourglass stabilization. Validate this explicit choice for the model; "
            f"the default quadrature_degree is {minimum_quadrature}.",
            UserWarning,
            stacklevel=2,
        )
    if domain.geometry.dim != 3 and not (
        domain.geometry.dim == 2 and (axisymmetric or getattr(study, "assumption", None) == "plane_strain")
    ):
        raise NotImplementedError(
            "Global creep supports 3D or 2D axisymmetric/plane-strain small-strain solids."
        )
    if isinstance(material, QuadratureMaterialMap) and any(
        isinstance(item, CreepPlasticityMaterial) for item in material.materials.values()
    ):
        raise NotImplementedError("Regional coupled creep/plasticity is not admitted yet.")
    if isinstance(material, CreepPlasticityMaterial):
        from ..constitutive._creep_plasticity_quadrature import CreepPlasticityQuadratureState

        if domain.comm.size != 1 or domain.geometry.dim != 3:
            raise NotImplementedError("Coupled creep/plasticity currently admits serial 3D only.")
        state = CreepPlasticityQuadratureState.create(domain, material=material, degree=quadrature_degree)
    else:
        state = CreepQuadratureState.create(domain, degree=quadrature_degree)
    selected_amplitude = (
        amplitudes.constant(1.0, name="held_creep_load")
        if amplitude is None
        else amplitudes.as_amplitude(amplitude, name="creep_load_amplitude")
    )
    load_factor = fem.Constant(domain, default_scalar_type(selected_amplitude(0.0)))
    strain_test = elasticity.embedded_strain(displacement.test, study=study)
    strain_trial = elasticity.embedded_strain(displacement.trial, study=study)
    stress = state.stress.function
    tangent = state.tangent.function
    weight = _axisymmetric.integration_weight(displacement.value, study)
    residual, jacobian = _material_equilibrium(
        stress, tangent, strain_test, strain_trial, state.measure, weight)
    if external_force is not None:
        residual -= load_factor * external_force.expression
    selected_bcs = []
    prescribed_values = []
    time_dependent_constraints = []
    for item in constraints or ():
        if hasattr(item, "bcs"):
            selected_bcs.extend(item.bcs)
            for constraint in getattr(item, "dirichlet", ()):
                value = getattr(constraint, "value", None)
                if value is not None and hasattr(value, "value"):
                    prescribed_values.append(
                        (
                            value,
                            np.asarray(value.value, dtype=float).copy(),
                            constraint.bc,
                        )
                    )
        elif hasattr(item, "bc"):
            selected_bcs.append(item.bc)
            if hasattr(item, "amplitude") and hasattr(item, "update"):
                time_dependent_constraints.append(item)
            else:
                value = getattr(item, "value", None)
                if value is not None and hasattr(value, "value"):
                    prescribed_values.append(
                        (value, np.asarray(value.value, dtype=float).copy(), item.bc)
                    )
        else:
            selected_bcs.append(item)
    options = newton() if solver_options is None else solver_options
    if isinstance(options, NewtonSolverOptions):
        options.require_residual_search()
    r, j = _newton.prepare(residual, jacobian, displacement.value, selected_bcs, options)
    return ImplicitCreepStep(
        name=name,
        solution=displacement.value,
        material=material,
        state=state,
        residual_form=r,
        tangent_form=j,
        external_force=external_force,
        load_factor=load_factor,
        amplitude=selected_amplitude,
        temperature=temperature,
        heat_fraction=heat_fraction,
        thermal_constraints=tuple(thermal_constraints),
        coupling_options=coupling_options,
        bcs=tuple(selected_bcs),
        prescribed_values=tuple(prescribed_values),
        time_dependent_constraints=tuple(time_dependent_constraints),
        duration=duration,
        incrementation=step_controls.normalize(incrementation),
        solver_options=options,
        creep_strain_error_tolerance=creep_strain_error_tolerance,
        time_unit=time_unit,
        material_points=material_points,
        unit_system=unit_system,
        study=study,
        progress=progress,
        status_file=status_file,
    )


__all__ = [
    "CreepEnergyFrame",
    "CreepIncrementInfo",
    "CreepPathInfo",
    "ImplicitCreepStep",
    "implicit_creep_step",
]
