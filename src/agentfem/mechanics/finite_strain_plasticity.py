# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Total-Lagrangian finite-strain plasticity equilibrium providers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import time

import numpy as np
import ufl
from dolfinx import fem
import dolfinx.fem.petsc as fem_petsc
from petsc4py import PETSc
from mpi4py import MPI

from .. import amplitudes
from .. import checkpointing
from .. import steps as step_controls
from ..constitutive import FiniteStrainJ2Logarithmic
from ..constitutive import MaterialQuadratureResponse
from ..constitutive.quadrature import QuadratureField, QuadratureMaterialMap
from ..boundary_models.contact_face_path import (
    accepted_face_record,
    validate_contact_face_path as _validate_contact_face_path,
)
from ..events import SolveEvent
from .._trial_failures import RecoverableTrialError
from ..solvers import (
    NewtonSolverOptions,
    _attach_elasticity_rigid_near_nullspace,
    create_ksp,
    newton,
    solve_matrix_system,
)


_MIXED_J2_MAXIMUM_BULK_TO_SHEAR_RATIO = 1.0e4


def _validate_contact_feature_path(
    path: object, *, accepted_factor: float, accepted_count: int,
    complete: bool,
) -> dict[str, dict[str, object]]:
    """Reject malformed or falsely complete accepted-path feature evidence."""

    expected = {
        "constraint", "accepted_station_count", "last_factor",
        "maximum_sampled_mixed_feature_slave_faces",
        "maximum_active_edge_points", "maximum_active_vertex_points",
        "all_observed_integrals_certified",
    }
    if not isinstance(path, dict):
        raise ValueError("Contact feature path must be a pair-keyed mapping.")
    validated = {}
    for name, record in path.items():
        if (
            not isinstance(name, str) or not name
            or not isinstance(record, dict) or set(record) != expected
            or record["constraint"] != name
        ):
            raise ValueError("Contact feature path pair identity or schema differs.")
        for key in (
            "accepted_station_count", "maximum_sampled_mixed_feature_slave_faces",
            "maximum_active_edge_points", "maximum_active_vertex_points",
        ):
            value = record[key]
            if type(value) is not int or value < (1 if key == "accepted_station_count" else 0):
                raise ValueError("Contact feature path contains an invalid count.")
        if (
            type(record["all_observed_integrals_certified"]) is not bool
            or type(record["last_factor"]) not in (int, float)
            or not np.isfinite(record["last_factor"])
            or abs(float(record["last_factor"]) - accepted_factor) > 1e-12
            or (
                complete
                and record["accepted_station_count"] != accepted_count + 1
            )
        ):
            raise ValueError("Contact feature path and accepted station disagree.")
        validated[name] = dict(record)
    return validated


def _mixed_j2_conditioning(material) -> dict[str, float]:
    """Apply a temporary guard to the subtractive mixed-tangent route.

    The first mixed implementation obtains the deviatoric algorithmic tangent
    by removing the analytic Hencky volumetric contribution from the complete
    material tangent.  That subtraction is accurate over the declared range,
    but loses significant digits for arbitrarily large bulk moduli.  Keep the
    limitation explicit until the material point owns a direct deviatoric
    tangent rather than silently returning a poorly conditioned Jacobian.
    """

    selected_materials = (
        tuple(material.materials.values())
        if isinstance(material, QuadratureMaterialMap)
        else (material,)
    )
    ratios = tuple(
        float(item.bulk_modulus / item.shear_modulus) for item in selected_materials
    )
    maximum = max(ratios)
    if maximum > _MIXED_J2_MAXIMUM_BULK_TO_SHEAR_RATIO * (
        1.0 + 32.0 * np.finfo(float).eps
    ):
        raise NotImplementedError(
            "The mixed finite-strain J2 implementation guard currently permits "
            "bulk/shear ratios up "
            f"to {_MIXED_J2_MAXIMUM_BULK_TO_SHEAR_RATIO:.0e}; received "
            f"{maximum:.6g}. This is a numerical-conditioning boundary of "
            "the current tangent extraction, not a material-model limit."
        )
    return {
        "maximum_requested_bulk_to_shear_ratio": maximum,
        "temporary_implementation_bulk_to_shear_ratio_ceiling": (
            _MIXED_J2_MAXIMUM_BULK_TO_SHEAR_RATIO
        ),
    }


def _embedded_deformation_gradient(displacement, *, dimension: int):
    """Return the 3D material-point gradient for 3D or 2D plane strain."""

    gradient = ufl.grad(displacement)
    if dimension == 3:
        return ufl.Identity(3) + gradient
    if dimension == 2:
        return ufl.as_tensor(
            (
                (1.0 + gradient[0, 0], gradient[0, 1], 0.0),
                (gradient[1, 0], 1.0 + gradient[1, 1], 0.0),
                (0.0, 0.0, 1.0),
            )
        )
    raise NotImplementedError(
        "Finite-strain J2 kinematics require 3D or 2D plane strain."
    )


def _embedded_displacement_gradient(displacement, *, dimension: int):
    """Return one 3D virtual/incremental gradient for mixed plane strain."""

    gradient = ufl.grad(displacement)
    if dimension == 3:
        return gradient
    if dimension == 2:
        return ufl.as_tensor(
            (
                (gradient[0, 0], gradient[0, 1], 0.0),
                (gradient[1, 0], gradient[1, 1], 0.0),
                (0.0, 0.0, 0.0),
            )
        )
    raise NotImplementedError(
        "Finite-strain J2 kinematics require 3D or 2D plane strain."
    )


def _raise_collective_transaction_problem(comm, local_problem, *, context: str) -> None:
    """Raise the same trial-state failure on every participating MPI rank."""

    problems = comm.allgather(local_problem)
    if not any(problem is not None for problem in problems):
        return
    rank = next(index for index, problem in enumerate(problems) if problem is not None)
    raise RuntimeError(f"Rank {rank}: {context} failed: {problems[rank]}")


def _mixed_hencky_j2_response(
    *,
    deformation_gradient,
    pressure,
    inverse_bulk_modulus,
    first_piola,
    cauchy_stress,
    tangent,
    strain_energy_density,
    elastic_energy_density,
) -> dict[str, np.ndarray]:
    """Replace the volumetric J2 response by an independent pressure.

    The logarithmic J2 return is isochoric, so its deviatoric Kirchhoff
    response is independent of the volumetric elastic law. The mixed field
    uses pressure equal to the mean Kirchhoff stress (positive in tension):
    ``tau = dev(tau_J2) + p I`` and ``p = kappa ln(J)``.

    The returned ``dP/dF`` is the exact linearization at fixed pressure. The
    off-diagonal displacement-pressure blocks and the pressure-pressure block
    belong to the mixed weak form rather than this point transformation.
    """

    gradients = np.asarray(deformation_gradient, dtype=float)
    pressures = np.asarray(pressure, dtype=float).reshape(-1)
    inverse_bulk = np.asarray(inverse_bulk_modulus, dtype=float).reshape(-1)
    piola = np.asarray(first_piola, dtype=float)
    cauchy = np.asarray(cauchy_stress, dtype=float)
    algorithmic = np.asarray(tangent, dtype=float)
    total_energy = np.asarray(strain_energy_density, dtype=float).reshape(-1)
    elastic_energy = np.asarray(elastic_energy_density, dtype=float).reshape(-1)
    point_count = len(gradients)
    expected_tensor = (point_count, 3, 3)
    expected_tangent = (point_count, 3, 3, 3, 3)
    if gradients.shape != expected_tensor:
        raise ValueError(
            "Mixed finite-strain J2 deformation gradients require shape "
            f"{expected_tensor}."
        )
    if piola.shape != expected_tensor or cauchy.shape != expected_tensor:
        raise ValueError(
            "Mixed finite-strain J2 stresses require one 3x3 tensor per point."
        )
    if algorithmic.shape != expected_tangent:
        raise ValueError(
            f"Mixed finite-strain J2 tangent requires shape {expected_tangent}."
        )
    if any(
        len(values) != point_count
        for values in (pressures, inverse_bulk, total_energy, elastic_energy)
    ):
        raise ValueError(
            "Mixed finite-strain J2 point arrays have inconsistent lengths."
        )
    if (
        not np.all(np.isfinite(gradients))
        or not np.all(np.isfinite(pressures))
        or not np.all(np.isfinite(inverse_bulk))
        or not np.all(np.isfinite(piola))
        or not np.all(np.isfinite(cauchy))
        or not np.all(np.isfinite(algorithmic))
        or not np.all(np.isfinite(total_energy))
        or not np.all(np.isfinite(elastic_energy))
        or np.any(inverse_bulk <= 0.0)
    ):
        raise ValueError(
            "Mixed finite-strain J2 response inputs must be finite and physical."
        )

    jacobians = np.linalg.det(gradients)
    if np.any(jacobians <= 0.0):
        raise ValueError(
            "Mixed finite-strain J2 requires positive deformation Jacobians."
        )
    inverse_transpose = np.linalg.inv(gradients).transpose(0, 2, 1)
    logarithmic_volume = np.log(jacobians)
    bulk = 1.0 / inverse_bulk

    mean_cauchy = np.trace(cauchy, axis1=1, axis2=2) / 3.0
    deviatoric_cauchy = cauchy - mean_cauchy[:, None, None] * np.eye(3)
    mixed_cauchy = deviatoric_cauchy + (pressures / jacobians)[:, None, None] * np.eye(
        3
    )
    mixed_piola = np.einsum(
        "p,pij,pjk->pik",
        jacobians,
        mixed_cauchy,
        inverse_transpose,
    )

    # C_vol = d[kappa ln(J) F^-T]/dF. Remove it from the displacement
    # material tangent, then add d[p F^-T]/dF at fixed p.
    outer = np.einsum(
        "pij,pkl->pijkl",
        inverse_transpose,
        inverse_transpose,
    )
    swapped = np.einsum(
        "pil,pkj->pijkl",
        inverse_transpose,
        inverse_transpose,
    )
    volumetric_tangent = (
        bulk[:, None, None, None, None] * outer
        - (bulk * logarithmic_volume)[:, None, None, None, None] * swapped
    )
    pressure_tangent = -pressures[:, None, None, None, None] * swapped
    mixed_tangent = algorithmic - volumetric_tangent + pressure_tangent

    old_volumetric_energy = 0.5 * bulk * logarithmic_volume**2
    mixed_potential_density = (
        pressures * logarithmic_volume - 0.5 * pressures**2 * inverse_bulk
    )
    # The saddle potential above owns the variational pressure equation, but
    # it is not a pointwise stored-energy density away from exact local
    # stationarity.  Report a nonnegative condensed energy representation.
    # It is pointwise equal to the primal volumetric storage only where
    # p=kappa*ln(J).  Integrating this representation does not make it the
    # primal physical-energy channel; external primal-energy comparisons must
    # use the explicit F/p/kappa energy diagnostic and retain its gap terms.
    condensed_volumetric_energy = 0.5 * pressures**2 * inverse_bulk
    energy_correction = condensed_volumetric_energy - old_volumetric_energy
    mixed_total_energy = total_energy + energy_correction
    mixed_elastic_energy = elastic_energy + energy_correction
    if not all(
        np.all(np.isfinite(values))
        for values in (
            mixed_piola,
            mixed_cauchy,
            mixed_tangent,
            mixed_total_energy,
            mixed_elastic_energy,
            mixed_potential_density,
        )
    ):
        raise ValueError(
            "Mixed finite-strain J2 transformation produced non-finite values."
        )
    return {
        "first_piola": mixed_piola,
        "cauchy_stress": mixed_cauchy,
        "tangent": mixed_tangent,
        "strain_energy_density": mixed_total_energy,
        "elastic_energy_density": mixed_elastic_energy,
        "mixed_potential_density": (
            mixed_potential_density + total_energy - old_volumetric_energy
        ),
        "logarithmic_volume": logarithmic_volume,
        "pressure_constraint_residual": (logarithmic_volume - pressures * inverse_bulk),
    }


@dataclass(frozen=True)
class FiniteStrainPlasticityIncrementInfo:
    increment: int
    attempt: int
    start_load_factor: float
    load_factor: float
    converged: bool
    iterations: int
    initial_residual_norm: float
    residual_norm: float
    plastic_points: int
    maximum_plastic_increment: float
    rejection_reason: str | None = None
    total_seconds: float = 0.0
    material_update_seconds: float = 0.0
    residual_assembly_seconds: float = 0.0
    tangent_assembly_seconds: float = 0.0
    linear_solve_seconds: float = 0.0
    line_search_seconds: float = 0.0
    linear_solve_calls: int = 0
    linear_iterations: int = 0
    linear_converged_reasons: tuple[int, ...] = ()
    normal_augmentations: int = 0
    maximum_inner_newton_iterations: int | None = None
    line_search_evaluations: int = 0
    normal_relaxation_factors: tuple[float, ...] = ()
    normal_acceleration_resets: int = 0

    @property
    def adaptation_iterations(self) -> int:
        """Newton difficulty, distinct from summed nested-procedure work."""

        return (self.iterations if self.maximum_inner_newton_iterations is None
                else self.maximum_inner_newton_iterations)

    def as_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, record) -> "FiniteStrainPlasticityIncrementInfo":
        return cls(
            increment=int(record["increment"]),
            attempt=int(record["attempt"]),
            start_load_factor=float(record["start_load_factor"]),
            load_factor=float(record["load_factor"]),
            converged=bool(record["converged"]),
            iterations=int(record["iterations"]),
            initial_residual_norm=float(record["initial_residual_norm"]),
            residual_norm=float(record["residual_norm"]),
            plastic_points=int(record["plastic_points"]),
            maximum_plastic_increment=float(record["maximum_plastic_increment"]),
            rejection_reason=record.get("rejection_reason"),
            total_seconds=float(record.get("total_seconds", 0.0)),
            material_update_seconds=float(
                record.get("material_update_seconds", 0.0)
            ),
            residual_assembly_seconds=float(
                record.get("residual_assembly_seconds", 0.0)
            ),
            tangent_assembly_seconds=float(
                record.get("tangent_assembly_seconds", 0.0)
            ),
            linear_solve_seconds=float(record.get("linear_solve_seconds", 0.0)),
            line_search_seconds=float(record.get("line_search_seconds", 0.0)),
            linear_solve_calls=int(record.get("linear_solve_calls", 0)),
            linear_iterations=int(record.get("linear_iterations", 0)),
            linear_converged_reasons=tuple(
                int(value) for value in record.get("linear_converged_reasons", ())
            ),
            normal_augmentations=int(record.get("normal_augmentations", 0)),
            normal_relaxation_factors=tuple(
                float(value) for value in record.get("normal_relaxation_factors", ())
            ),
            normal_acceleration_resets=int(record.get("normal_acceleration_resets", 0)),
            line_search_evaluations=int(record.get("line_search_evaluations", 0)),
            maximum_inner_newton_iterations=(
                None if record.get("maximum_inner_newton_iterations") is None
                else int(record["maximum_inner_newton_iterations"])
            ),
        )


@dataclass(frozen=True)
class FiniteStrainPlasticityPathInfo:
    """Accepted and attempted increments for a standard finite-strain J2 path."""

    increments: tuple[FiniteStrainPlasticityIncrementInfo, ...]
    attempts: tuple[FiniteStrainPlasticityIncrementInfo, ...]
    incrementation: object

    @property
    def converged(self) -> bool:
        return (
            bool(self.increments)
            and all(item.converged for item in self.increments)
            and abs(self.increments[-1].load_factor - 1.0) <= 1.0e-12
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "finite_strain_j2_standard_load_path",
            "converged": self.converged,
            "accepted_increment_count": len(self.increments),
            "attempt_count": len(self.attempts),
            "incrementation": self.incrementation.summary(),
            "increments": tuple(item.as_dict() for item in self.increments),
            "attempts": tuple(item.as_dict() for item in self.attempts),
        }


@dataclass(frozen=True)
class FiniteStrainJ2EnergyFrame:
    """Accepted work and material-energy evidence at one load coordinate."""

    load_factor: float
    load_amplitude: float
    stored_energy: float
    plastic_dissipation: float
    internal_energy: float
    natural_load_work: float
    prescribed_motion_work: float
    external_work: float
    mechanical_energy_residual: float
    contact_potential: float = 0.0
    tool_work: float = 0.0
    pair_tool_work: tuple[tuple[str, float], ...] = ()
    friction_dissipation: float = 0.0
    friction_separation_release: float = 0.0
    normal_contact_work: float | None = None
    normal_contact_work_bound: float | None = None
    normal_contact_open_gap_work: float | None = None

    def __post_init__(self) -> None:
        normal = (self.normal_contact_work, self.normal_contact_work_bound,
                  self.normal_contact_open_gap_work)
        if any(value is not None for value in normal):
            if (any(value is None for value in normal) or not np.isfinite(normal).all()
                    or self.normal_contact_work_bound < 0
                    or max(abs(self.normal_contact_work), abs(self.normal_contact_open_gap_work),
                           abs(self.normal_contact_work - self.normal_contact_open_gap_work))
                    > self.normal_contact_work_bound
                    + 32*np.finfo(float).eps*max(self.normal_contact_work_bound, 1e-30)):
                raise ValueError("Invalid accepted normal-contact work/bound channels.")
        selected = tuple(self.pair_tool_work)
        names = tuple(str(name) for name, _ in selected)
        if len(set(names)) != len(names) or any(not name for name in names):
            raise ValueError("Accepted rigid-tool work requires distinct nonempty pair names.")
        if selected and (
            not all(np.isfinite(value) for _, value in selected)
            or not np.isclose(
                sum(value for _, value in selected), self.tool_work,
                rtol=1.0e-10, atol=1.0e-12,
            )
        ):
            raise ValueError("Accepted per-tool work must sum to the total tool work.")
        if any(
            not np.isfinite(value) or value < 0.0
            for value in (self.friction_dissipation, self.friction_separation_release)
        ):
            raise ValueError("Accepted friction loss channels must be finite and nonnegative.")

    def as_dict(self) -> dict[str, object]:
        values = {
            name: None if getattr(self, name) is None else float(getattr(self, name))
            for name in self.__dataclass_fields__
            if name != "pair_tool_work"
        }
        values["pair_tool_work"] = dict(self.pair_tool_work)
        return values

    @classmethod
    def from_dict(cls, record) -> "FiniteStrainJ2EnergyFrame":
        required = {
            name: float(record[name])
            for name in cls.__dataclass_fields__
            if name not in {
                "contact_potential", "tool_work", "pair_tool_work",
                "friction_dissipation", "friction_separation_release",
                "normal_contact_work", "normal_contact_work_bound", "normal_contact_open_gap_work",
            }
        }
        pair_work = record.get("pair_tool_work", {})
        if not isinstance(pair_work, dict):
            raise ValueError("Checkpoint pair-tool work must be a named mapping.")
        return cls(
            **required,
            contact_potential=float(record.get("contact_potential", 0.0)),
            tool_work=float(record.get("tool_work", 0.0)),
            pair_tool_work=tuple(
                (str(name), float(value)) for name, value in pair_work.items()
            ),
            friction_dissipation=float(record.get("friction_dissipation", 0.0)),
            friction_separation_release=float(
                record.get("friction_separation_release", 0.0)
            ),
            **{name: None if record.get(name) is None else float(record[name])
               for name in ("normal_contact_work", "normal_contact_work_bound",
                            "normal_contact_open_gap_work")},
        )


@dataclass
class FiniteStrainJ2StateTransaction:
    """Constraint-neutral trial/commit state for finite-strain J2 Newton.

    An equilibrium provider owns kinematic enforcement; this transaction owns
    only constitutive state and response fields. Keeping those responsibilities
    separate lets ordinary strong boundaries, serial affine elimination, and
    distributed ``dolfinx_mpc`` consume exactly the same material update.
    """

    solution: object
    accepted_solution: object
    material: FiniteStrainJ2Logarithmic | QuadratureMaterialMap
    response: MaterialQuadratureResponse
    deformation_gradient_old: object
    deformation_gradient_new: object
    deformation_gradient: QuadratureField
    equivalent_stress: QuadratureField
    pressure_evaluator: object | None = field(default=None, repr=False)
    mixed_pressure: QuadratureField | None = None
    inverse_bulk_modulus: QuadratureField | None = None
    logarithmic_volume: QuadratureField | None = None
    mixed_potential_density: QuadratureField | None = None
    accepted_factor: float = field(default=0.0, init=False)
    last_plastic_points: int = field(default=0, init=False)
    last_maximum_plastic_increment: float = field(default=0.0, init=False)
    last_maximum_pressure_projection_defect: float = field(
        default=0.0,
        init=False,
    )
    _response_linearization_generation: int = field(
        default=0,
        init=False,
        repr=False,
    )
    _response_linearization_origin: tuple[float, float, float] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _accepted_linearization_generation: int | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _accepted_linearization_origin: tuple[float, float, float] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _retain_trial_response: bool = field(default=False, init=False, repr=False)
    _retained_trial_digest: bytes | None = field(default=None, init=False, repr=False)

    @contextmanager
    def _trial_response_reuse_scope(self):
        """Permit one-shot material reuse within one serial outer equilibrium.

        Only the built-in, displacement-only J2 transaction is admitted. MPI,
        regional/user laws and mixed pressure keep the ordinary refresh route.
        No retained evidence crosses an increment, failure, or restart.
        """
        enabled = (
            type(self) is FiniteStrainJ2StateTransaction
            and type(self.material) is FiniteStrainJ2Logarithmic
            and self.pressure_evaluator is None
            and self.response.domain.comm.size == 1
            and not self._retain_trial_response
        )
        if not enabled:
            yield
            return
        self._retain_trial_response = True
        self._retained_trial_digest = None
        try:
            yield
        finally:
            self._retain_trial_response = False
            self._retained_trial_digest = None

    def _reuse_trial_response(self, *, start_factor, target_factor) -> bool:
        """Consume retained evidence, or request the ordinary material update."""
        retained, self._retained_trial_digest = self._retained_trial_digest, None
        if (not self._retain_trial_response or retained is None
                or type(self.material) is not FiniteStrainJ2Logarithmic
                or self.pressure_evaluator is not None
                or self.response.domain.comm.size != 1):
            return False
        from ._retained_trial_response import retained_trial_digest

        try:
            gradients = self._evaluate_gradients()
            current = retained_trial_digest(
                self, *gradients, start_factor=start_factor, target_factor=target_factor,
            )
        except Exception:
            # The regular refresh owns structured constitutive failure/cutback.
            return False
        return current == retained

    def algorithmic_linearization_evidence(
        self,
        *,
        start_factor: float,
        target_factor: float,
    ) -> dict[str, object]:
        """Verify and describe the retained accepted-increment tangent.

        A restart or accepted-boundary reconstruction evaluates the material
        with identical old and new states. Although that refresh preserves
        stress, its tangent is not the algorithmic tangent of the increment
        that reached the boundary. The generation check prevents result
        recovery from silently assigning those different semantics to one
        homogenized tangent.
        """

        expected = (
            float(start_factor),
            float(start_factor),
            float(target_factor),
        )
        if (
            self._accepted_linearization_generation is None
            or self._response_linearization_generation
            != self._accepted_linearization_generation
            or self._response_linearization_origin != expected
            or self._accepted_linearization_origin != expected
        ):
            raise RuntimeError(
                "The current material tangent is not the retained "
                "linearization of the last accepted load increment. A "
                "restart or accepted-boundary refresh preserves stress but "
                "must not be published as the previous increment's "
                "algorithmic tangent."
            )
        return {
            "linearization_state_basis": "pre_increment_committed_state",
            "committed_load_factor": expected[0],
            "start_load_factor": expected[1],
            "target_load_factor": expected[2],
            "response_generation": int(self._response_linearization_generation),
        }

    def initialize(self) -> None:
        """Restore the declared initial state before the first snapshot."""

        if abs(self.accepted_factor) > 1.0e-15:
            raise RuntimeError(
                "This finite-strain J2 step has already accepted material "
                "history. Create a new Step for a fresh path or restore a "
                "checkpoint through the restart lifecycle."
            )
        self.accepted_solution.x.array[:] = self.solution.x.array
        self.accepted_solution.x.scatter_forward()
        self.response.rollback()
        self.refresh_trial(start_factor=0.0, target_factor=0.0)
        self._retained_trial_digest = None

    def prepare_resume(self) -> None:
        """Rebuild trial response fields from one restored accepted boundary."""

        self.solution.x.array[:] = self.accepted_solution.x.array
        self.solution.x.scatter_forward()
        self.response.rollback()
        self.refresh_trial(
            start_factor=self.accepted_factor,
            target_factor=self.accepted_factor,
        )
        self._retained_trial_digest = None

    def _evaluate_gradients(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.response.state.evaluate_expression(
                self.deformation_gradient_old,
                value_shape=(3, 3),
            ),
            self.response.state.evaluate_expression(
                self.deformation_gradient_new,
                value_shape=(3, 3),
            ),
        )

    def refresh_trial(
        self,
        *,
        start_factor: float,
        target_factor: float,
    ):
        self._retained_trial_digest = None
        comm = self.response.domain.comm
        old_gradient = None
        new_gradient = None
        committed_peeq = None
        setup_problem = None
        try:
            old_gradient, new_gradient = self._evaluate_gradients()
            committed_peeq = np.asarray(
                self.response.state.committed["equivalent_plastic_strain"].values,
                dtype=float,
            ).reshape(-1)
        except Exception as exc:
            setup_problem = f"{type(exc).__name__}: {exc}"
        _raise_collective_transaction_problem(
            comm,
            setup_problem,
            context="finite-strain J2 trial setup",
        )
        result = self.response.update(
            self.material,
            deformation_gradient_old=old_gradient,
            deformation_gradient_new=new_gradient,
            time=float(target_factor),
            time_increment=max(
                float(target_factor) - float(start_factor),
                np.finfo(float).eps,
            ),
            commit=False,
        )
        if self.pressure_evaluator is not None:
            mixed_problem = None
            try:
                pressure = self.response.state.evaluate_expression(
                    self.pressure_evaluator,
                    value_shape=(),
                ).reshape(-1)
                transformed = _mixed_hencky_j2_response(
                    deformation_gradient=new_gradient,
                    pressure=pressure,
                    inverse_bulk_modulus=self.inverse_bulk_modulus.values,
                    first_piola=self.response.first_piola_stress.values,
                    cauchy_stress=self.response.cauchy_stress.values,
                    tangent=self.response.tangent.values,
                    strain_energy_density=(self.response.strain_energy_density.values),
                    elastic_energy_density=(
                        self.response.stored_energy_density_components["ELENER"].values
                    ),
                )
                self.response.first_piola_stress.assign(transformed["first_piola"])
                self.response.cauchy_stress.assign(transformed["cauchy_stress"])
                self.response.tangent.assign(transformed["tangent"])
                self.response.strain_energy_density.assign(
                    transformed["strain_energy_density"]
                )
                self.response.stored_energy_density_components["ELENER"].assign(
                    transformed["elastic_energy_density"]
                )
                self.mixed_pressure.assign(pressure)
                self.logarithmic_volume.assign(transformed["logarithmic_volume"])
                self.mixed_potential_density.assign(
                    transformed["mixed_potential_density"]
                )
                mixed_components = dict(result.stored_energy_density_components)
                mixed_components["ELENER"] = transformed["elastic_energy_density"]
                result = replace(
                    result,
                    cauchy_stress=transformed["cauchy_stress"],
                    consistent_tangent=transformed["tangent"].reshape((-1, 9, 9)),
                    strain_energy_density=transformed["strain_energy_density"],
                    stored_energy_density_components=mixed_components,
                )
                local_pressure_residual = float(
                    np.max(
                        np.abs(transformed["pressure_constraint_residual"]),
                        initial=0.0,
                    )
                )
            except Exception as exc:
                mixed_problem = f"{type(exc).__name__}: {exc}"
                local_pressure_residual = 0.0
            mixed_problems = comm.allgather(mixed_problem)
            if any(problem is not None for problem in mixed_problems):
                self.response.rollback()
                rank = next(
                    index
                    for index, problem in enumerate(mixed_problems)
                    if problem is not None
                )
                raise RuntimeError(
                    f"Rank {rank}: mixed finite-strain J2 response failed: "
                    f"{mixed_problems[rank]}"
                )
            self.last_maximum_pressure_projection_defect = float(
                comm.allreduce(local_pressure_residual, op=MPI.MAX)
            )
        equivalent_stress = None
        local_count = 0
        local_maximum = 0.0
        diagnostics_problem = None
        try:
            stress = np.asarray(result.cauchy_stress, dtype=float)
            mean = np.trace(stress, axis1=1, axis2=2) / 3.0
            deviator = stress - mean[:, None, None] * np.eye(3)
            equivalent_stress = np.sqrt(
                np.maximum(
                    0.0,
                    1.5 * np.sum(deviator * deviator, axis=(1, 2)),
                )
            )
            trial_peeq = np.asarray(
                self.response.state.trial["equivalent_plastic_strain"].values,
                dtype=float,
            ).reshape(-1)
            increments = trial_peeq - committed_peeq
            point_count = len(self.response.state.reference_field.points)
            cell_map = self.response.domain.topology.index_map(
                self.response.domain.topology.dim
            )
            owned_points = int(cell_map.size_local) * point_count
            local_count = int(np.count_nonzero(increments[:owned_points] > 1.0e-14))
            local_maximum = float(np.max(increments[:owned_points], initial=0.0))
        except Exception as exc:
            diagnostics_problem = f"{type(exc).__name__}: {exc}"
        _raise_collective_transaction_problem(
            comm,
            diagnostics_problem,
            context="finite-strain J2 trial diagnostics",
        )
        self.deformation_gradient.assign(new_gradient)
        self.equivalent_stress.assign(equivalent_stress)
        self.last_plastic_points = int(comm.allreduce(local_count, op=MPI.SUM))
        self.last_maximum_plastic_increment = float(
            comm.allreduce(local_maximum, op=MPI.MAX)
        )
        self._response_linearization_generation += 1
        self._response_linearization_origin = (
            float(self.accepted_factor),
            float(start_factor),
            float(target_factor),
        )
        if self._retain_trial_response and type(self.material) is FiniteStrainJ2Logarithmic:
            from ._retained_trial_response import retained_trial_digest

            try:
                self._retained_trial_digest = retained_trial_digest(
                    self, old_gradient, new_gradient,
                    start_factor=start_factor, target_factor=target_factor,
                )
            except Exception:
                # Optional reuse evidence must not change refresh semantics.
                self._retained_trial_digest = None
        return result

    def commit_increment(
        self,
        *,
        start_factor: float,
        target_factor: float,
    ) -> None:
        self._retained_trial_digest = None
        expected_origin = (
            float(self.accepted_factor),
            float(start_factor),
            float(target_factor),
        )
        if self._response_linearization_origin != expected_origin:
            raise RuntimeError(
                "Finite-strain J2 commit requires the converged response "
                "linearization from the same load increment."
            )
        self.response.commit()
        self.accepted_solution.x.array[:] = self.solution.x.array
        self.accepted_solution.x.scatter_forward()
        self.accepted_factor = float(target_factor)
        self._accepted_linearization_generation = (
            self._response_linearization_generation
        )
        self._accepted_linearization_origin = expected_origin

    def rollback_increment(self, *, accepted_factor: float) -> None:
        self.response.rollback()
        self.accepted_factor = float(accepted_factor)
        self.refresh_trial(
            start_factor=self.accepted_factor,
            target_factor=self.accepted_factor,
        )
        self._retained_trial_digest = None

    def snapshot_accepted_boundary(self) -> dict[str, object]:
        """Capture the compact state needed to undo a provisional commit.

        Copying the 81-component material tangent at every increment would be
        prohibitive for a large RVE.  The committed internal variables and the
        accepted nodal field are the irreducible history; all response fields
        are deterministically reconstructed from them during restoration.
        """

        return {
            "accepted_factor": float(self.accepted_factor),
            "accepted_solution": self.accepted_solution.x.array.copy(),
            "committed_state": self.response.snapshot(),
            "last_plastic_points": int(self.last_plastic_points),
            "last_maximum_plastic_increment": float(
                self.last_maximum_plastic_increment
            ),
            "last_maximum_pressure_projection_defect": float(
                self.last_maximum_pressure_projection_defect
            ),
        }

    def restore_accepted_boundary(self, snapshot: dict[str, object]) -> None:
        """Restore one committed boundary after output/checkpoint failure."""

        self.response.restore(snapshot["committed_state"])
        self.accepted_solution.x.array[:] = snapshot["accepted_solution"]
        self.accepted_solution.x.scatter_forward()
        self.accepted_factor = float(snapshot["accepted_factor"])
        self.prepare_resume()
        self.last_plastic_points = int(snapshot["last_plastic_points"])
        self.last_maximum_plastic_increment = float(
            snapshot["last_maximum_plastic_increment"]
        )
        self.last_maximum_pressure_projection_defect = float(
            snapshot.get("last_maximum_pressure_projection_defect", 0.0)
        )

    def snapshot_runtime_state(self) -> dict[str, object]:
        """Capture the complete mutable transaction boundary for recovery."""

        return {
            "accepted_factor": float(self.accepted_factor),
            "last_plastic_points": int(self.last_plastic_points),
            "last_maximum_plastic_increment": float(
                self.last_maximum_plastic_increment
            ),
            "last_maximum_pressure_projection_defect": float(
                self.last_maximum_pressure_projection_defect
            ),
            "committed_state": self.response.snapshot(),
            "trial_state": {
                name: np.asarray(selected.values).copy()
                for name, selected in self.response.state.trial.items()
            },
            "first_piola_stress": self.response.first_piola_stress.values.copy(),
            "cauchy_stress": self.response.cauchy_stress.values.copy(),
            "tangent": self.response.tangent.values.copy(),
            "strain_energy_density": (
                self.response.strain_energy_density.values.copy()
            ),
            "stored_energy_density_components": {
                name: field.values.copy()
                for name, field in (
                    self.response.stored_energy_density_components.items()
                )
            },
            "deformation_gradient": self.deformation_gradient.values.copy(),
            "equivalent_stress": self.equivalent_stress.values.copy(),
            "mixed_pressure": (
                None
                if self.mixed_pressure is None
                else self.mixed_pressure.values.copy()
            ),
            "logarithmic_volume": (
                None
                if self.logarithmic_volume is None
                else self.logarithmic_volume.values.copy()
            ),
            "mixed_potential_density": (
                None
                if self.mixed_potential_density is None
                else self.mixed_potential_density.values.copy()
            ),
            "response_linearization_generation": int(
                self._response_linearization_generation
            ),
            "response_linearization_origin": self._response_linearization_origin,
            "accepted_linearization_generation": (
                self._accepted_linearization_generation
            ),
            "accepted_linearization_origin": self._accepted_linearization_origin,
        }

    def restore_runtime_state(self, snapshot: dict[str, object]) -> None:
        """Restore state and derived response fields after a failed operation."""

        self._retained_trial_digest = None
        self.response.restore(snapshot["committed_state"])
        for name, selected in self.response.state.trial.items():
            selected.assign(snapshot["trial_state"][name])
        self.response.first_piola_stress.assign(snapshot["first_piola_stress"])
        self.response.cauchy_stress.assign(snapshot["cauchy_stress"])
        self.response.tangent.assign(snapshot["tangent"])
        self.response.strain_energy_density.assign(snapshot["strain_energy_density"])
        for name, field in self.response.stored_energy_density_components.items():
            field.assign(snapshot["stored_energy_density_components"][name])
        self.deformation_gradient.assign(snapshot["deformation_gradient"])
        self.equivalent_stress.assign(snapshot["equivalent_stress"])
        if self.mixed_pressure is not None:
            self.mixed_pressure.assign(snapshot["mixed_pressure"])
            self.logarithmic_volume.assign(snapshot["logarithmic_volume"])
            self.mixed_potential_density.assign(snapshot["mixed_potential_density"])
        self.accepted_factor = float(snapshot["accepted_factor"])
        self.last_plastic_points = int(snapshot["last_plastic_points"])
        self.last_maximum_plastic_increment = float(
            snapshot["last_maximum_plastic_increment"]
        )
        self.last_maximum_pressure_projection_defect = float(
            snapshot.get("last_maximum_pressure_projection_defect", 0.0)
        )
        self._response_linearization_generation = int(
            snapshot.get("response_linearization_generation", 0)
        )
        response_origin = snapshot.get("response_linearization_origin")
        self._response_linearization_origin = (
            None
            if response_origin is None
            else tuple(float(value) for value in response_origin)
        )
        accepted_generation = snapshot.get("accepted_linearization_generation")
        self._accepted_linearization_generation = (
            None if accepted_generation is None else int(accepted_generation)
        )
        accepted_origin = snapshot.get("accepted_linearization_origin")
        self._accepted_linearization_origin = (
            None
            if accepted_origin is None
            else tuple(float(value) for value in accepted_origin)
        )

    def snapshot(self) -> dict[str, object]:
        """Return the complete mutable boundary for generic state ownership."""

        return self.snapshot_runtime_state()

    def portable_nodal_state(self) -> dict[str, object] | None:
        """Expose mixed primary fields without serializing a mixed dof layout.

        The common portable serializer is deliberately defined on standalone
        nodal fields.  A mixed solution therefore crosses the checkpoint
        boundary as four explicit scientific fields and is reassembled by the
        owning state transaction after loading.
        """

        if self.pressure_evaluator is None:
            return None
        return {
            "U": self.solution.sub(0).collapse(),
            "MEAN_KIRCHHOFF_STRESS": self.solution.sub(1).collapse(),
            "U_ACCEPTED": self.accepted_solution.sub(0).collapse(),
            "MEAN_KIRCHHOFF_STRESS_ACCEPTED": (
                self.accepted_solution.sub(1).collapse()
            ),
        }

    def restore_portable_nodal_state(self, state) -> None:
        """Reassemble a portable mixed checkpoint into both live states."""

        if self.pressure_evaluator is None:
            raise TypeError("Split nodal-state restoration belongs only to mixed J2.")
        expected = {
            "U",
            "MEAN_KIRCHHOFF_STRESS",
            "U_ACCEPTED",
            "MEAN_KIRCHHOFF_STRESS_ACCEPTED",
        }
        if set(state) != expected:
            raise ValueError(
                "Mixed finite-strain J2 checkpoint fields differ from the "
                "declared U/mean-Kirchhoff-stress state."
            )

        displacement_space, displacement_map = self.solution.function_space.sub(
            0
        ).collapse()
        pressure_space, pressure_map = self.solution.function_space.sub(1).collapse()
        del displacement_space, pressure_space
        displacement_map = np.asarray(
            (
                displacement_map[0]
                if isinstance(displacement_map, (list, tuple))
                else displacement_map
            ),
            dtype=np.int64,
        )
        pressure_map = np.asarray(
            pressure_map[0]
            if isinstance(pressure_map, (list, tuple))
            else pressure_map,
            dtype=np.int64,
        )

        def restore(function, displacement_name, pressure_name):
            displacement = state[displacement_name]
            pressure = state[pressure_name]
            if len(displacement.x.array) != len(displacement_map) or len(
                pressure.x.array
            ) != len(pressure_map):
                raise ValueError(
                    "Mixed checkpoint subfield layout differs from the "
                    "current displacement-pressure space."
                )
            function.x.array[displacement_map] = displacement.x.array
            function.x.array[pressure_map] = pressure.x.array
            function.x.scatter_forward()

        restore(
            self.solution,
            "U",
            "MEAN_KIRCHHOFF_STRESS",
        )
        restore(
            self.accepted_solution,
            "U_ACCEPTED",
            "MEAN_KIRCHHOFF_STRESS_ACCEPTED",
        )

    def restore(self, snapshot: dict[str, object]) -> None:
        """Restore a generic state snapshot without changing increment policy."""

        self.restore_runtime_state(snapshot)

    def snapshot_fields(self) -> dict[str, object]:
        fields = {
            "F": self.deformation_gradient,
            "P": self.response.first_piola_stress,
            "S": self.response.cauchy_stress,
            "MISES": self.equivalent_stress,
            "SENER": self.response.strain_energy_density,
            "FP": self.response.state.committed["plastic_deformation_gradient"],
            "PEEQ": self.response.state.committed["equivalent_plastic_strain"],
            "PDENER": self.response.state.committed["plastic_dissipation"],
        }
        fields.update(self.response.stored_energy_density_components)
        if self.mixed_potential_density is not None:
            fields["MIXED_POTENTIAL"] = self.mixed_potential_density
        return fields

    def populate_result(self, result) -> tuple[object, ...]:
        from ..results import recover_integration_point_field

        descriptions = {
            "F": "Deformation gradient at accepted integration points.",
            "P": "First Piola stress at accepted integration points.",
            "S": "Cauchy stress at accepted integration points.",
            "MISES": "Von Mises stress at accepted integration points.",
            "SENER": (
                "Stored primal elastic and hardening energy density."
                if self.pressure_evaluator is None
                else (
                    "Condensed mixed elastic-energy plus hardening-energy "
                    "representation; not automatically primal."
                )
            ),
            "ELENER": (
                "Recoverable Hencky elastic free-energy density."
                if self.pressure_evaluator is None
                else (
                    "Condensed mixed elastic-energy representation; not a "
                    "primal physical-energy value unless p = kappa*ln(J) "
                    "holds pointwise."
                )
            ),
            "HARDENER": "Stored linear-isotropic-hardening free-energy density.",
            "FP": "Committed plastic deformation gradient.",
            "PEEQ": "Committed equivalent plastic strain.",
            "PDENER": (
                "Committed cumulative irrecoverable plastic dissipation "
                "density per reference volume."
            ),
            "MIXED_POTENTIAL": (
                "Stationary mixed variational density; unlike ELENER this "
                "is not interpreted as pointwise stored energy."
            ),
        }
        recovered_fields = []
        for name, source in self.snapshot_fields().items():
            result.add_field(
                name,
                source.function,
                location="quadrature_points",
                description=descriptions[name],
                processing={
                    "source_position": "quadrature_points",
                    "method": (
                        "constitutive_state"
                        if name in {"FP", "PEEQ", "PDENER"}
                        else "accepted_constitutive_response"
                    ),
                    "representation": "quadrature_values",
                    "postprocessed": False,
                    "committed": name in {"FP", "PEEQ", "PDENER"},
                },
                sampling=source,
            )
            recovered = recover_integration_point_field(
                source,
                name=f"{name}_CELL",
            )
            result.add_field(
                recovered.name,
                recovered.field,
                unit=recovered.unit,
                location=recovered.location,
                description=recovered.description,
                processing=recovered.processing,
            )
            recovered_fields.append(recovered.field)
        peeq = self.response.state.committed["equivalent_plastic_strain"]
        pdener = self.response.state.committed["plastic_dissipation"]
        weights = pdener.owned_physical_weights()
        local_dissipation = float(
            np.dot(weights, np.asarray(pdener.owned_values).reshape(-1))
        )
        plastic_dissipation = float(
            pdener.function.function_space.mesh.comm.allreduce(
                local_dissipation,
                op=MPI.SUM,
            )
        )
        result.add_quantities(
            {
                "maximum_equivalent_plastic_strain": peeq.global_max(),
                "plastic_integration_points": peeq.global_count_nonzero(
                    tolerance=1.0e-14
                ),
                "accepted_load_factor": self.accepted_factor,
                "plastic_dissipation": plastic_dissipation,
            },
            kind="diagnostic",
        )
        return tuple(recovered_fields)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "finite_strain_j2_state_transaction",
            "accepted_factor": self.accepted_factor,
            "material": self.material.summary(),
            "response": self.response.summary(),
            "last_plastic_points": self.last_plastic_points,
            "last_maximum_plastic_increment": (self.last_maximum_plastic_increment),
            "formulation": (
                "mixed_u_p_quadratic_hencky"
                if self.pressure_evaluator is not None
                else "displacement_quadratic_hencky"
            ),
            "pressure_measure": (
                None
                if self.pressure_evaluator is None
                else "mean_kirchhoff_stress_positive_in_tension"
            ),
            "last_maximum_quadrature_pressure_projection_defect": (
                self.last_maximum_pressure_projection_defect
            ),
            "energy_scope": (
                "SENER = ELENER + HARDENER; mixed ELENER uses the condensed "
                "p^2/(2*kappa) representation and is pointwise primal only "
                "when p=kappa*ln(J); explicit primal comparisons require the "
                "mixed J2 energy diagnostic with signed gap, orthogonality, "
                "constraint-defect, and decomposition-residual channels; "
                "PDENER is cumulative irrecoverable plastic dissipation"
            ),
        }


@dataclass
class FiniteStrainJ2StandardProblem:
    """Stateful Total-Lagrangian J2 equilibrium with ordinary strong BCs.

    The standard-boundary and affine/MPC routes deliberately remain separate
    nonlinear lowerings: they eliminate constrained degrees of freedom in
    different ways.  They nevertheless consume the same quadrature material
    transaction, output fields, increment controls, and restart state.
    """

    name: str
    solution: object
    accepted_solution: object
    material: FiniteStrainJ2Logarithmic | QuadratureMaterialMap
    response: MaterialQuadratureResponse
    residual_form: object
    tangent_form: object
    deformation_gradient_old: object
    deformation_gradient_new: object
    load_factor: object
    amplitude: amplitudes.Amplitude
    bcs: tuple[object, ...]
    value_path: object
    incrementation: object
    solver_options: NewtonSolverOptions
    state_transaction: FiniteStrainJ2StateTransaction
    output_every: int | None = 1
    output_factors: tuple[float, ...] = ()
    required_load_factors: tuple[float, ...] = ()
    progress: object = True
    status_file: object | None = None
    checkpoint_policy: object | None = None
    procedure: object | None = None
    step_number: int = 1
    quadrature_degree: int = 2
    constraint_identity: tuple[object, ...] = ()
    load_identity: object | None = None
    accepted_load_factor: float = field(default=0.0, init=False)
    accepted_increments: list[FiniteStrainPlasticityIncrementInfo] = field(
        default_factory=list, init=False
    )
    attempted_increments: list[FiniteStrainPlasticityIncrementInfo] = field(
        default_factory=list, init=False
    )
    next_increment_size: float | None = field(default=None, init=False)
    snapshots: list[object] = field(default_factory=list, init=False)
    execution_events: list[object] = field(default_factory=list, init=False)
    checkpoints: list[object] = field(default_factory=list, init=False)
    energy_history: list[FiniteStrainJ2EnergyFrame] = field(
        default_factory=list,
        init=False,
    )
    energy_history_complete: bool = field(default=True, init=False)
    contact_feature_path: dict[str, dict[str, object]] = field(
        default_factory=dict, init=False,
    )
    contact_feature_path_complete: bool = field(default=True, init=False)
    contact_face_path: dict[str, dict[str, object]] = field(
        default_factory=dict, init=False,
    )
    contact_face_path_complete: bool = field(default=True, init=False)
    last_solve_info: FiniteStrainPlasticityPathInfo | None = field(
        default=None,
        init=False,
    )
    _tangent_matrix: object | None = field(default=None, init=False, repr=False)
    _linear_ksp: object | None = field(default=None, init=False, repr=False)
    _rigid_near_nullspace: object | None = field(default=None, init=False, repr=False)
    _line_search_trial_count: int = field(default=0, init=False, repr=False)
    external_force: object | None = field(default=None, repr=False)
    follower_loads: bool = False
    contact_provider: object | None = None
    contact_energy_form: object | None = field(default=None, repr=False)
    strong_constraint_assets: tuple[object, ...] = ()
    contact_constrained_dofs: object = field(default_factory=tuple, repr=False)

    @property
    def constraint_assets(self) -> tuple[object, ...]:
        return self.strong_constraint_assets + self._contact_providers()

    def _contact_providers(self) -> tuple[object, ...]:
        if self.contact_provider is None:
            return ()
        return tuple(getattr(self.contact_provider, "providers", (self.contact_provider,)))

    def _feature_path_pair_names(self) -> tuple[str, ...]:
        from ..boundary_models.closed_polyhedron import ClosedTriangulatedRigidSolid
        from ..boundary_models.convex_polyhedron import ConvexPolyhedralRigidSurface
        from ..boundary_models.rigid import TriangulatedRigidSurface

        return tuple(
            str(provider.name) for provider in self._contact_providers()
            if not hasattr(provider, "current_face_diagnostics") and (
                isinstance(
                    getattr(provider, "surface", None),
                    (ClosedTriangulatedRigidSolid, ConvexPolyhedralRigidSurface),
                ) or (
                    isinstance(getattr(provider, "surface", None), TriangulatedRigidSurface)
                    and getattr(provider, "contact_integration", None)
                    == "reviewed_planar_branch_partition"
                )
            )
        )

    def _face_path_pair_names(self) -> tuple[str, ...]:
        return tuple(
            str(provider.name) for provider in self._contact_providers()
            if hasattr(provider, "current_face_diagnostics")
        )

    def _record_accepted_contact_faces(self, factor: float) -> None:
        """Summarize only fully certified faces at an accepted configuration."""

        names = set(self._face_path_pair_names())
        for provider in self._contact_providers():
            name = str(provider.name)
            if name not in names:
                continue
            old = self.contact_face_path.get(name)
            if old is not None and abs(float(old["last_factor"]) - factor) <= 1e-12:
                continue
            self.contact_face_path[name] = accepted_face_record(
                provider, factor=factor, previous=old
            )

    def _record_accepted_contact_features(self, factor: float) -> None:
        """Keep bounded, accepted-path feature evidence independent of output frames.

        This records observations, not a whole-face integration certificate.
        Every update replaces its immutable-by-convention summary so the
        increment rollback snapshot can retain the previous mapping cheaply.
        """

        from ..boundary_models.contact_feature_path import sampled_feature_observation

        names = set(self._feature_path_pair_names())
        for provider in self._contact_providers():
            if provider.name not in names:
                continue
            name = str(provider.name)
            old = self.contact_feature_path.get(name)
            if old is not None and abs(float(old["last_factor"]) - factor) <= 1e-12:
                continue
            observation = sampled_feature_observation(provider)
            mixed = observation["mixed"]
            edge = observation["edge"]
            vertex = observation["vertex"]
            certified = observation["certified"]
            self.contact_feature_path[name] = {
                "constraint": name,
                "accepted_station_count": (
                    1 if old is None else int(old["accepted_station_count"]) + 1
                ),
                "last_factor": float(factor),
                "maximum_sampled_mixed_feature_slave_faces": max(
                    mixed,
                    0 if old is None else int(
                        old["maximum_sampled_mixed_feature_slave_faces"]
                    ),
                ),
                "maximum_active_edge_points": max(
                    edge,
                    0 if old is None else int(old["maximum_active_edge_points"]),
                ),
                "maximum_active_vertex_points": max(
                    vertex,
                    0 if old is None else int(old["maximum_active_vertex_points"]),
                ),
                "all_observed_integrals_certified": (
                    certified if old is None else
                    bool(old["all_observed_integrals_certified"]) and certified
                ),
            }

    def _snapshot_contact_runtime(self, *, line_search=False):
        provider = self.contact_provider
        if line_search and hasattr(provider, "snapshot_line_search_state"):
            return provider.snapshot_line_search_state()
        if provider is None or not hasattr(provider, "snapshot_runtime_state"):
            return None
        return provider.snapshot_runtime_state()

    def _restore_contact_runtime(self, saved, *, line_search=False) -> None:
        provider = self.contact_provider
        if line_search and hasattr(provider, "restore_line_search_state"):
            provider.restore_line_search_state(saved)
            return
        if provider is not None and hasattr(provider, "restore_runtime_state"):
            provider.restore_runtime_state(saved)

    def checkpoint_capabilities(self) -> checkpointing.CheckpointCapabilities:
        # Capability discovery also inspects a procedure before its numerical
        # state is constructed. Optional controls must not require assembly just
        # to describe the ordinary checkpoint contract.
        prediction = getattr(
            getattr(self, "incrementation", None), "inelastic_prediction_safety", None
        ) is not None
        return checkpointing.CheckpointCapabilities(
            schemas=(
                "agentfem.finite-strain-j2-standard-checkpoint.v2",
                "agentfem.finite-strain-j2-standard-checkpoint.v1",
            ),
            boundary="accepted_increment",
            payload_scope="full_restart_state",
            state_components=(
                "accepted displacement/deformation and optional mixed pressure state",
                "quadrature plastic state",
                "load-path ledger",
                "accepted work and material-energy ledger",
                "solver continuation controls",
            ),
            atomic_publication=True,
            rank_count_portability=(
                "unsupported"
                if self.contact_provider is not None or prediction
                else "requires_portable_policy"
            ),
            identity_scope=(
                "mesh and function space",
                "material and quadrature schema",
                "constraints, loads, and solver controls",
            ),
            limitations=(("accepted inelastic prediction is serial only",) if prediction else ()) + (
                "serial layout checkpoints are not portable",
                "distributed writes require the portable format",
            ),
            evidence=(("serial accepted-increment prediction restart",) if prediction else (
                ("serial finite-J2/rigid-contact accepted restart",)
                if self.contact_provider is not None
                else ("MPI cross-rank-count portable restart",)
            )),
        )

    def _apply_loading(self, coordinate: float) -> None:
        factor = self.amplitude(coordinate)
        self.load_factor.value = PETSc.ScalarType(factor)
        self.value_path.update(factor)
        if self.contact_provider is not None and self.contact_provider.has_prescribed_motion:
            # Prescribed tool pose follows the same resolved Step amplitude
            # as strong values and natural loads, not the raw path coordinate.
            # A fixed tool has no motion coordinate. In particular, a signed
            # cyclic loading amplitude must not be rejected as an invalid pose.
            self.contact_provider.update_motion(factor)

    def _snapshot_loading_state(self) -> dict[str, object]:
        state = {
            "load_factor": np.asarray(self.load_factor.value).copy(),
            "prescribed_values": self.value_path.snapshot_runtime_state(),
        }
        if self.contact_provider is not None:
            if hasattr(self.contact_provider, "snapshot_motion"):
                state["contact_motion_state"] = self.contact_provider.snapshot_motion()
            elif self.contact_provider.motion_factor is not None:
                state["contact_motion_state"] = float(
                    np.asarray(self.contact_provider.motion_factor.value).reshape(-1)[0]
                )
        return state

    def _restore_loading_state(self, state: dict[str, object]) -> None:
        self.load_factor.value = state["load_factor"]
        self.value_path.restore_runtime_state(state["prescribed_values"])
        if self.contact_provider is not None and "contact_motion_state" in state:
            if hasattr(self.contact_provider, "restore_motion"):
                self.contact_provider.restore_motion(state["contact_motion_state"])
            else:
                self.contact_provider.update_motion(state["contact_motion_state"])

    def _contact_duals(self):
        if self.contact_provider is None:
            return ()
        previous = getattr(self, "_constraint_dual_state", None)
        self._constraint_dual_state = "accepted"
        try:
            if hasattr(self.contact_provider, "dual_evidences"):
                return self.contact_provider.dual_evidences(self)
            return (self.contact_provider.dual_evidence(self),)
        finally:
            self._constraint_dual_state = previous

    def _contact_dual(self):
        if self.contact_provider is None:
            return None
        selected = self._contact_duals()
        if len(selected) != 1:
            raise ValueError("A single contact dual was requested for multiple rigid tools.")
        return selected[0]

    def _evaluate_gradients(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.response.state.evaluate_expression(
                self.deformation_gradient_old,
                value_shape=(3, 3),
            ),
            self.response.state.evaluate_expression(
                self.deformation_gradient_new,
                value_shape=(3, 3),
            ),
        )

    def _update_response(
        self,
        *,
        start_factor: float,
        target_factor: float,
    ):
        result = self.state_transaction.refresh_trial(
            start_factor=start_factor,
            target_factor=target_factor,
        )
        return result, self.state_transaction.last_maximum_plastic_increment

    def _correction_rhs(self):
        # Reject invalid geometry before allocating a PETSc residual. A failed
        # trial must not retain the previous contact tangent or leak its vector.
        self._rigid_contact_trial = None
        if self._uses_implicit_rigid_contact():
            self._rigid_contact_trial = self.contact_provider.evaluate()
        residual = fem_petsc.assemble_vector(self.residual_form)
        if self._uses_implicit_rigid_contact():
            self.contact_provider.add_residual(residual, self._rigid_contact_trial)
            if len(self.contact_constrained_dofs):
                # DOLFINx lifts the UFL/material tangent below.  The native
                # contact tangent must lift the same prescribed correction
                # before constrained residual rows are replaced by set_bc.
                bc_delta = np.zeros_like(self.solution.x.array)
                for bc in self.bcs:
                    bc.set(bc_delta, x0=self.solution.x.array, alpha=1.0)
                if np.any(bc_delta):
                    contact_lifting = self._rigid_contact_trial.tangent_action(
                        bc_delta.reshape(-1, 3)
                    )
                    with residual.localForm() as local:
                        local.array[:] += contact_lifting.reshape(-1)
        fem_petsc.apply_lifting(
            residual,
            [self.tangent_form],
            [self.bcs],
            x0=[self.solution.x.petsc_vec],
            alpha=-1.0,
        )
        residual.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        residual.scale(-1.0)
        fem_petsc.set_bc(
            residual,
            self.bcs,
            x0=self.solution.x.petsc_vec,
            alpha=1.0,
        )
        return residual, float(residual.norm())

    def _assemble_tangent(self):
        """Assemble into one persistent matrix and reuse one configured KSP."""

        first_assembly = self._tangent_matrix is None
        if first_assembly:
            self._tangent_matrix = fem_petsc.assemble_matrix(
                self.tangent_form,
                bcs=self.bcs,
            )
            self._linear_ksp = create_ksp(
                self._tangent_matrix.comm,
                self.solver_options.linear_solver,
            )
        else:
            self._tangent_matrix.zeroEntries()
            fem_petsc.assemble_matrix(
                self._tangent_matrix,
                self.tangent_form,
                bcs=self.bcs,
            )
        if self._uses_implicit_rigid_contact():
            contribution = getattr(self, "_rigid_contact_trial", None)
            if contribution is None:
                raise RuntimeError("Implicit contact tangent requires the current residual trial.")
            self.contact_provider.add_tangent(
                self._tangent_matrix, contribution,
                constrained_dofs=self.contact_constrained_dofs,
            )
        self._tangent_matrix.assemble()
        if (
            first_assembly
            and self._uses_implicit_rigid_contact()
            and self.solver_options.linear_solver.pc_type.lower() == "gamg"
        ):
            self._rigid_near_nullspace = _attach_elasticity_rigid_near_nullspace(
                self._tangent_matrix, self.solution.function_space,
            )
        return self._tangent_matrix

    def _uses_implicit_rigid_contact(self) -> bool:
        from ..boundary_models._certified_face_trial_provider import (
            DolfinxCombinedCertifiedFaceContactTrialProvider,
            DolfinxCertifiedFaceContactTrialProvider,
        )
        from ..boundary_models._mixed_face_point_trial_provider import (
            DolfinxMixedFacePointContactTrialProvider,
        )
        from ..boundary_models.dolfinx_implicit_facet_contact import (
            DolfinxImplicitRigidContact,
        )

        from ..boundary_models.dolfinx_implicit_facet_contact import (
            DolfinxImplicitRigidContacts,
        )

        return isinstance(
            self.contact_provider,
            (
                DolfinxImplicitRigidContact,
                DolfinxImplicitRigidContacts,
                DolfinxCertifiedFaceContactTrialProvider,
                DolfinxCombinedCertifiedFaceContactTrialProvider,
                DolfinxMixedFacePointContactTrialProvider,
            ),
        )

    def _assign_trial(self, base, direction, alpha: float) -> None:
        self.solution.x.array[:] = base
        self.solution.x.array[: len(direction)] += alpha * direction
        self.solution.x.scatter_forward()

    def _line_search(
        self,
        base,
        direction,
        base_norm: float,
        *,
        start_factor: float,
        target_factor: float,
    ) -> tuple[float, PETSc.Vec | None, float | None]:
        """Return damping and an accepted total residual owned by the caller.

        Basic search does not evaluate a trial residual. Backtracking returns
        its already-evaluated PETSc Vec only for an accepted trial; rejected
        vectors are destroyed here, and the next Newton iteration destroys
        the accepted vector after using it.
        """

        options = self.solver_options
        alpha = 1.0
        self._line_search_trial_count = 0
        if options.line_search in {None, "basic"}:
            self._assign_trial(base, direction, alpha)
            return alpha, None, None
        contact_boundary = self._snapshot_contact_runtime(line_search=True)
        while alpha + 1.0e-15 >= options.minimum_step_length:
            self._line_search_trial_count += 1
            self._assign_trial(base, direction, alpha)
            try:
                self._update_response(
                    start_factor=start_factor,
                    target_factor=target_factor,
                )
                rhs, trial_norm = self._correction_rhs()
            except RecoverableTrialError as exc:
                self.solution.x.array[:] = base
                self.solution.x.scatter_forward()
                self.response.rollback()
                self._restore_contact_runtime(contact_boundary, line_search=True)
                self._rigid_contact_trial = None
                # Recompute from unchanged committed history only on failure;
                # successful searches need no full quadrature/tangent copies.
                self._update_response(
                    start_factor=start_factor, target_factor=target_factor,
                )
                from ..diagnostics import SolveEventRecorder

                SolveEventRecorder(self.execution_events).emit(SolveEvent(
                    "trial_rejected", self.name, display=False,
                    start_factor=start_factor, target_factor=target_factor,
                    step_length=alpha,
                    message=f"{exc.code}: {exc.provider}: {exc.status}: {exc}",
                    metrics={"alpha": alpha,
                             "trial_evaluation": float(self._line_search_trial_count)},
                ))
                alpha *= options.line_search_reduction
                continue
            if np.isfinite(trial_norm) and trial_norm < base_norm:
                # This is already the next Newton state. Retain its material
                # trial and total residual instead of evaluating both again.
                return alpha, rhs, trial_norm
            rhs.destroy()
            alpha *= options.line_search_reduction
        self.solution.x.array[:] = base
        self.solution.x.scatter_forward()
        self.response.rollback()
        self._restore_contact_runtime(contact_boundary, line_search=True)
        self._rigid_contact_trial = None
        return 0.0, None, None

    def _solve_increment(
        self, *, increment: int, attempt: int, start_factor: float, target_factor: float,
    ) -> FiniteStrainPlasticityIncrementInfo:
        from ..boundary_models._augmented_plane_trial_provider import (
            DolfinxAugmentedPlaneTrialProvider,
        )

        coordinates = dict(
            increment=increment, attempt=attempt,
            start_factor=start_factor, target_factor=target_factor,
        )
        if isinstance(self.contact_provider, DolfinxAugmentedPlaneTrialProvider):
            from ._normal_augmentation_procedure import solve_augmented_plane_increment

            return solve_augmented_plane_increment(self, self.contact_provider, **coordinates)
        return self._solve_frozen_increment(**coordinates)

    def _solve_frozen_increment(
        self,
        *,
        increment: int,
        attempt: int,
        start_factor: float,
        target_factor: float,
    ) -> FiniteStrainPlasticityIncrementInfo:
        started = time.perf_counter()
        # Newton and residual backtracking operate on the current affine
        # Dirichlet space. Scaling a nonzero boundary correction inside line
        # search otherwise compares residuals for different boundary data.
        # This changes only the provisional iterate; the enclosing increment
        # snapshot still owns rollback and the accepted material configuration.
        for bc in self.bcs:
            bc.set(self.solution.x.array)
        self.solution.x.scatter_forward()
        material_update_seconds = 0.0
        residual_assembly_seconds = 0.0
        tangent_assembly_seconds = 0.0
        linear_solve_seconds = 0.0
        line_search_seconds = 0.0
        line_search_evaluations = 0
        linear_solve_calls = 0
        linear_iterations = 0
        linear_reasons: list[int] = []
        initial_norm = None
        norm = float("inf")
        maximum_increment = 0.0
        plastic_points = 0
        converged = False
        rejection_reason = None
        iteration = 0
        accepted_line_trial: tuple[PETSc.Vec, float] | None = None
        for iteration in range(self.solver_options.maximum_iterations + 1):
            if accepted_line_trial is None:
                stage_started = time.perf_counter()
                result, maximum_increment = self._update_response(
                    start_factor=start_factor,
                    target_factor=target_factor,
                )
                material_update_seconds += time.perf_counter() - stage_started
                del result
                stage_started = time.perf_counter()
                try:
                    rhs, norm = self._correction_rhs()
                except RecoverableTrialError as exc:
                    # The accepted boundary was validated by solve(). A
                    # target configuration (including a basic Newton trial)
                    # can still leave the contact domain. Let the existing
                    # increment controller restore and reduce this attempt.
                    # Unsupported geometry still raises its original error.
                    residual_assembly_seconds += time.perf_counter() - stage_started
                    rejection_reason = str(exc)
                    break
                residual_assembly_seconds += time.perf_counter() - stage_started
            else:
                rhs, norm = accepted_line_trial
                accepted_line_trial = None
            plastic_points = self.state_transaction.last_plastic_points
            maximum_increment = self.state_transaction.last_maximum_plastic_increment
            if initial_norm is None:
                initial_norm = norm
            threshold = (
                self.solver_options.absolute_tolerance
                + self.solver_options.relative_tolerance * initial_norm
            )
            if np.isfinite(norm) and norm <= threshold:
                rhs.destroy()
                converged = True
                break
            if not np.isfinite(norm):
                rhs.destroy()
                rejection_reason = "Newton residual is non-finite"
                break
            if iteration == self.solver_options.maximum_iterations:
                rhs.destroy()
                rejection_reason = (
                    "Newton reached maximum iterations "
                    f"({self.solver_options.maximum_iterations}) with "
                    f"residual {norm:.6g} above threshold {threshold:.6g}"
                )
                break
            stage_started = time.perf_counter()
            tangent = self._assemble_tangent()
            tangent_assembly_seconds += time.perf_counter() - stage_started
            correction = rhs.duplicate()
            correction.set(0.0)
            stage_started = time.perf_counter()
            linear = solve_matrix_system(
                tangent,
                rhs,
                correction,
                self.solver_options.linear_solver,
                ksp=self._linear_ksp,
                raise_on_failure=False,
            )
            linear_solve_seconds += time.perf_counter() - stage_started
            linear_solve_calls += 1
            linear_iterations += linear.iterations
            linear_reasons.append(linear.converged_reason)
            rhs.destroy()
            if not linear.converged:
                correction.destroy()
                rejection_reason = (
                    "linear solver did not converge "
                    f"(KSP reason {linear.converged_reason})"
                )
                break
            base = self.solution.x.array.copy()
            direction = correction.array_r.copy()
            correction.destroy()
            stage_started = time.perf_counter()
            alpha, trial_rhs, trial_norm = self._line_search(
                base,
                direction,
                norm,
                start_factor=start_factor,
                target_factor=target_factor,
            )
            line_search_seconds += time.perf_counter() - stage_started
            line_search_evaluations += self._line_search_trial_count
            if alpha == 0.0:
                rejection_reason = (
                    "line search found no acceptable trial step "
                    f"at residual {norm:.6g} within declared minimum_step_length="
                    f"{self.solver_options.minimum_step_length:.6g} "
                    f"({self._line_search_trial_count} trial evaluations)"
                )
                break
            if trial_rhs is not None:
                assert trial_norm is not None
                accepted_line_trial = trial_rhs, trial_norm
        comm = self.solution.function_space.mesh.comm

        def collective_max(value: float) -> float:
            return float(comm.allreduce(float(value), op=MPI.MAX))

        return FiniteStrainPlasticityIncrementInfo(
            increment=increment,
            attempt=attempt,
            start_load_factor=start_factor,
            load_factor=target_factor,
            converged=converged,
            iterations=iteration,
            initial_residual_norm=float(initial_norm or 0.0),
            residual_norm=float(norm),
            plastic_points=plastic_points,
            maximum_plastic_increment=maximum_increment,
            rejection_reason=rejection_reason,
            total_seconds=collective_max(time.perf_counter() - started),
            material_update_seconds=collective_max(material_update_seconds),
            residual_assembly_seconds=collective_max(residual_assembly_seconds),
            tangent_assembly_seconds=collective_max(tangent_assembly_seconds),
            linear_solve_seconds=collective_max(linear_solve_seconds),
            line_search_seconds=collective_max(line_search_seconds),
            line_search_evaluations=int(comm.allreduce(line_search_evaluations, op=MPI.MAX)),
            linear_solve_calls=int(comm.allreduce(linear_solve_calls, op=MPI.MAX)),
            linear_iterations=int(comm.allreduce(linear_iterations, op=MPI.MAX)),
            linear_converged_reasons=tuple(linear_reasons),
        )

    def _restore_accepted(self) -> None:
        self.solution.x.array[:] = self.accepted_solution.x.array
        self.solution.x.scatter_forward()
        self._apply_loading(self.accepted_load_factor)
        self.state_transaction.rollback_increment(
            accepted_factor=self.accepted_load_factor,
        )

    def _full_residual_reaction_field(self, *, name: str):
        """Assemble material, external and native-contact residual once."""

        from ..problems import _reaction_field

        reaction = _reaction_field(self.residual_form, self.solution, name=name)
        if self._uses_implicit_rigid_contact():
            contact = fem.Function(self.solution.function_space)
            self.contact_provider.add_residual(
                contact.x.petsc_vec, self.contact_provider.evaluate(),
            )
            contact.x.petsc_vec.ghostUpdate(
                addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE,
            )
            reaction.x.array[:] += contact.x.array
            reaction.x.scatter_forward()
        return reaction

    def _assembled_reaction_values(self) -> np.ndarray:
        """Observe full residual without changing the material trial state."""

        return self._full_residual_reaction_field(name="RF_WORK").x.array.copy()

    def _integrate_quadrature_scalar(self, field) -> float:
        values = np.asarray(field.owned_values, dtype=float).reshape(-1)
        weights = field.owned_physical_weights()
        local = float(np.dot(weights, values))
        return float(
            self.solution.function_space.mesh.comm.allreduce(local, op=MPI.SUM)
        )

    def _contact_potential(self) -> float:
        if self._uses_implicit_rigid_contact():
            local = self.contact_provider.evaluate().potential_energy
            return float(self.solution.function_space.mesh.comm.allreduce(local, op=MPI.SUM))
        if self.contact_energy_form is None:
            return 0.0
        local = float(fem.assemble_scalar(self.contact_energy_form))
        return float(self.solution.function_space.mesh.comm.allreduce(local, op=MPI.SUM))

    def _natural_load_work_increment(
        self,
        previous_displacement,
        *,
        start_external_force_values,
        previous_amplitude: float,
        current_amplitude: float,
    ) -> float:
        if self.external_force is None:
            return 0.0
        current_force = self._assembled_external_force_values()
        start_force = np.asarray(start_external_force_values, dtype=float)
        index_map = self.solution.function_space.dofmap.index_map
        owned = int(index_map.size_local) * int(
            self.solution.function_space.dofmap.index_map_bs
        )
        delta = self.solution.x.array[:owned] - np.asarray(previous_displacement)[:owned]
        local = float(
            np.vdot(
                0.5
                * (
                    float(previous_amplitude) * start_force[:owned]
                    + float(current_amplitude) * current_force[:owned]
                ),
                delta,
            ).real
        )
        return float(
            self.solution.function_space.mesh.comm.allreduce(local, op=MPI.SUM)
        )

    def _assembled_external_force_values(self) -> np.ndarray | None:
        if self.external_force is None:
            return None
        vector = fem_petsc.assemble_vector(fem.form(self.external_force.expression))
        vector.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        values = vector.array_r.copy()
        vector.destroy()
        return values

    def _prescribed_motion_work_increment(
        self,
        previous_displacement,
        *,
        start_reaction_values,
        current_reaction_values,
    ) -> float:
        previous = np.asarray(previous_displacement, dtype=float)
        start_reaction = np.asarray(start_reaction_values, dtype=float)
        current_reaction = np.asarray(current_reaction_values, dtype=float)
        local = 0.0
        visited: set[int] = set()
        for bc in self.bcs:
            dofs, owned = bc.dof_indices()
            for dof in np.asarray(dofs[:owned], dtype=np.int32):
                index = int(dof)
                if index in visited:
                    continue
                visited.add(index)
                increment = float(self.solution.x.array[index] - previous[index])
                local += 0.5 * (
                    float(start_reaction[index]) + float(current_reaction[index])
                ) * increment
        return float(
            self.solution.function_space.mesh.comm.allreduce(local, op=MPI.SUM)
        )

    def _record_energy(
        self,
        load_factor: float,
        *,
        previous_displacement,
        start_reaction_values,
        start_external_force_values,
        previous_amplitude: float,
        start_contact_duals=(),
    ) -> None:
        """Commit one path-consistent work/energy frame after material commit."""

        providers = self._contact_providers()
        has_normal_work = any(hasattr(item, "normal_work_increment") for item in providers)
        if not all(getattr(item, "physical_contact_potential_available", True)
                   or hasattr(item, "normal_work_increment") for item in providers):
            self.energy_history_complete = False
            return
        if not self.energy_history_complete:
            return
        stored = self._integrate_quadrature_scalar(
            self.response.strain_energy_density
        )
        dissipation = self._integrate_quadrature_scalar(
            self.response.state.committed["plastic_dissipation"]
        )
        if self._uses_implicit_rigid_contact():
            contact_contribution = self.contact_provider.evaluate()
            # An augmented functional is not recoverable contact energy.
            # The bounded hard-normal route has no physical contact spring;
            # its signed numerical work is accounted separately below.
            contact_potential = 0.0 if has_normal_work else contact_contribution.potential_energy
            contact_potential = float(self.solution.function_space.mesh.comm.allreduce(
                contact_potential, op=MPI.SUM,
            ))
            contact_parts = (
                tuple(item for _, item in contact_contribution.pairs)
                if hasattr(contact_contribution, "pairs")
                else (contact_contribution,)
            )
        else:
            contact_potential = self._contact_potential()
            contact_parts = ()
        friction_dissipation = 0.0
        friction_release = 0.0
        for provider, contribution in zip(
            self._contact_providers() if contact_parts else (),
            contact_parts,
            strict=True,
        ):
            if (
                getattr(provider, "friction_state", None) is not None
                and contribution.friction_assembly is None
            ):
                raise RuntimeError("Frictional rigid pair omitted its energy assembly.")
            if not getattr(provider, "physical_contact_potential_available", True):
                continue
            if contribution.friction_assembly is None:
                continue
            friction_dissipation += contribution.friction_assembly.cumulative_dissipation
            friction_release += contribution.friction_assembly.cumulative_separation_release
        amplitude = float(self.amplitude(load_factor))
        current_reaction = self._assembled_reaction_values()
        natural_increment = self._natural_load_work_increment(
            previous_displacement,
            start_external_force_values=start_external_force_values,
            previous_amplitude=previous_amplitude,
            current_amplitude=amplitude,
        )
        prescribed_increment = self._prescribed_motion_work_increment(
            previous_displacement,
            start_reaction_values=start_reaction_values,
            current_reaction_values=current_reaction,
        )
        tool_increment = 0.0
        pair_work = (
            dict(self.energy_history[-1].pair_tool_work)
            if self.energy_history else {}
        )
        if self.contact_provider is not None and self.contact_provider.has_prescribed_motion:
            starting = {
                item.constraint_name: item for item in start_contact_duals
            }
            current = self._contact_duals()
            if set(starting) != {item.constraint_name for item in current}:
                raise RuntimeError("Moving contact requires matching accepted starting duals.")
            if self.energy_history and not pair_work and len(current) == 1:
                # Read an older single-pair serial checkpoint without the
                # optional per-pair ledger while preserving its total work.
                pair_work[current[0].constraint_name] = self.energy_history[-1].tool_work
            for item in current:
                old = starting[item.constraint_name]
                if item.coordinate is None:
                    pair_work.setdefault(item.constraint_name, 0.0)
                    continue
                increment = float(0.5 * np.dot(
                    old.force + item.force,
                    item.coordinate - old.coordinate,
                ))
                pair_work[item.constraint_name] = (
                    pair_work.get(item.constraint_name, 0.0) + increment
                )
                tool_increment += increment
        elif self.contact_provider is not None:
            pair_work = {
                item.name: pair_work.get(item.name, 0.0)
                for item in self._contact_providers()
            }
        previous_natural = 0.0
        previous_prescribed = 0.0
        previous_tool = 0.0
        if self.energy_history:
            previous_natural = self.energy_history[-1].natural_load_work
            previous_prescribed = self.energy_history[-1].prescribed_motion_work
            previous_tool = self.energy_history[-1].tool_work
        natural_work = previous_natural + natural_increment
        prescribed_work = previous_prescribed + prescribed_increment
        tool_work = previous_tool + tool_increment
        external_work = natural_work + prescribed_work + tool_work
        # Separation release is numerical penalty-energy loss, not Coulomb
        # dissipation; keep both explicit even when closing the work ledger.
        internal_energy = (
            stored + dissipation + contact_potential
            + friction_dissipation + friction_release
        )
        normal_work = normal_bound = normal_open_work = None
        if has_normal_work:
            previous = self.energy_history[-1] if self.energy_history else None
            normal_work = previous.normal_contact_work if previous else 0.0
            normal_bound = previous.normal_contact_work_bound if previous else 0.0
            normal_open_work = previous.normal_contact_open_gap_work if previous else 0.0
            if any(value is None for value in (normal_work, normal_bound, normal_open_work)):
                raise RuntimeError("Normal-contact work history is incomplete; missing work cannot be reconstructed.")
            for provider in providers:
                if hasattr(provider, "normal_work_increment"):
                    work = provider.normal_work_increment()
                    normal_work += work.relative_work
                    normal_bound += work.absolute_work_bound
                    normal_open_work += work.open_gap_work
        self.energy_history.append(
            FiniteStrainJ2EnergyFrame(
                load_factor=float(load_factor),
                load_amplitude=amplitude,
                stored_energy=stored,
                plastic_dissipation=dissipation,
                internal_energy=internal_energy,
                natural_load_work=natural_work,
                prescribed_motion_work=prescribed_work,
                external_work=external_work,
                mechanical_energy_residual=external_work - internal_energy,
                contact_potential=contact_potential,
                tool_work=tool_work,
                pair_tool_work=tuple(sorted(pair_work.items())),
                friction_dissipation=friction_dissipation,
                friction_separation_release=friction_release,
                normal_contact_work=normal_work,
                normal_contact_work_bound=normal_bound,
                normal_contact_open_gap_work=normal_open_work,
            )
        )

    def _validate_normal_work_history(self, history, accepted, complete):
        """A legacy incomplete ledger stays unavailable; never infer missing work."""

        if not complete or not any(hasattr(item, "normal_work_increment")
                                   for item in self._contact_providers()):
            return
        if len(history) != len(accepted):
            raise ValueError("Normal-contact work history does not cover every accepted increment.")
        previous_bound = previous_work = previous_open_work = 0.0
        for frame, increment in zip(history, accepted, strict=True):
            if (frame.normal_contact_work is None
                    or not np.isfinite(frame.load_factor)
                    or abs(frame.load_factor - increment.load_factor) > 1e-12
                    or frame.normal_contact_work_bound < previous_bound):
                raise ValueError("Normal-contact work history is incomplete or inconsistent.")
            increment_bound = frame.normal_contact_work_bound - previous_bound
            increment_work = frame.normal_contact_work - previous_work
            increment_open_work = frame.normal_contact_open_gap_work - previous_open_work
            tolerance = 64*np.finfo(float).eps*max(frame.normal_contact_work_bound, 1e-30)
            if max(abs(increment_work), abs(increment_open_work),
                   abs(increment_work-increment_open_work)) > increment_bound + tolerance:
                raise ValueError("Normal-contact work increment exceeds its recorded bound.")
            previous_bound = frame.normal_contact_work_bound
            previous_work = frame.normal_contact_work
            previous_open_work = frame.normal_contact_open_gap_work

    def _snapshot_increment_boundary(self) -> dict[str, object]:
        """Capture the accepted boundary before one provisional attempt."""

        return {
            "solution": self.solution.x.array.copy(),
            "state": self.state_transaction.snapshot_accepted_boundary(),
            "accepted_load_factor": float(self.accepted_load_factor),
            "accepted_increments": list(self.accepted_increments),
            "attempted_increments": list(self.attempted_increments),
            "snapshots": list(self.snapshots),
            "checkpoints": list(self.checkpoints),
            "execution_events": list(self.execution_events),
            "energy_history": list(self.energy_history),
            "energy_history_complete": bool(self.energy_history_complete),
            "contact_feature_path": dict(self.contact_feature_path),
            "contact_feature_path_complete": bool(self.contact_feature_path_complete),
            "contact_face_path": dict(self.contact_face_path),
            "contact_face_path_complete": bool(self.contact_face_path_complete),
            "next_increment_size": self.next_increment_size,
            "loading": self._snapshot_loading_state(),
            "contact_runtime_state": self._snapshot_contact_runtime(),
        }

    def _restore_increment_boundary(self, boundary: dict[str, object]) -> None:
        """Undo every mutable effect of one failed increment attempt."""

        self.solution.x.array[:] = boundary["solution"]
        self.solution.x.scatter_forward()
        self.state_transaction.restore_accepted_boundary(boundary["state"])
        self.accepted_load_factor = float(boundary["accepted_load_factor"])
        self.accepted_increments[:] = boundary["accepted_increments"]
        self.attempted_increments[:] = boundary["attempted_increments"]
        self.snapshots[:] = boundary["snapshots"]
        self.checkpoints[:] = boundary["checkpoints"]
        self.execution_events[:] = boundary["execution_events"]
        self.energy_history[:] = boundary["energy_history"]
        self.energy_history_complete = bool(boundary["energy_history_complete"])
        self.contact_feature_path = dict(boundary["contact_feature_path"])
        self.contact_feature_path_complete = bool(
            boundary["contact_feature_path_complete"]
        )
        self.contact_face_path = dict(boundary["contact_face_path"])
        self.contact_face_path_complete = bool(boundary["contact_face_path_complete"])
        self.next_increment_size = boundary["next_increment_size"]
        self._restore_loading_state(boundary["loading"])
        self._restore_contact_runtime(boundary["contact_runtime_state"])
        self._rigid_contact_trial = None

    def _record_failure(
        self,
        emit,
        message: str,
        *,
        info: FiniteStrainPlasticityIncrementInfo | None = None,
        target_factor: float | None = None,
    ) -> None:
        """Emit one terminal event without weakening rollback semantics."""

        selected_target = (
            self.accepted_load_factor if target_factor is None else float(target_factor)
        )
        emit(
            SolveEvent(
                "step_failed",
                self.name,
                step_number=self.step_number,
                increment=(
                    len(self.accepted_increments) + 1
                    if info is None
                    else info.increment
                ),
                attempt=(
                    len(self.attempted_increments) if info is None else info.attempt
                ),
                start_factor=(
                    self.accepted_load_factor
                    if info is None
                    else info.start_load_factor
                ),
                target_factor=selected_target,
                iteration=0 if info is None else info.iterations,
                residual_norm=None if info is None else info.residual_norm,
                message=str(message),
            )
        )
        self.last_solve_info = FiniteStrainPlasticityPathInfo(
            tuple(self.accepted_increments),
            tuple(self.attempted_increments),
            self.incrementation,
        )

    def solve(self, *, until: float = 1.0):
        """Advance the normalized load path with commit/cutback discipline."""

        if self.checkpoint_policy is not None:
            checkpointing.validate_policy(self, self.checkpoint_policy)
        selected_until = float(until)
        if not self.accepted_load_factor < selected_until <= 1.0:
            raise ValueError(
                "until must exceed the accepted load factor and be at most one."
            )
        if self.output_every is not None and int(self.output_every) <= 0:
            raise ValueError("Finite-strain J2 output_every must be positive.")

        from ..diagnostics import (
            SolveEventRecorder,
            StandardRunReporter,
            compose_reporters,
        )
        from .._nonlinear_problems import _load_snapshot

        recorder = SolveEventRecorder(self.execution_events)
        if self.progress is True:
            visible = StandardRunReporter(
                self.solution.function_space.mesh.comm,
                status_file=self.status_file,
                show_iterations=False,
            )
        elif self.progress in (False, None):
            visible = None
        else:
            visible = self.progress
        reporter = compose_reporters(recorder, visible)

        def emit(event) -> None:
            if reporter is not None:
                reporter.emit(event)

        accepted = self.accepted_load_factor
        entry_solution = self.solution.x.array.copy()
        entry_accepted_solution = self.accepted_solution.x.array.copy()
        entry_runtime = self.state_transaction.snapshot_runtime_state()
        entry_events = list(self.execution_events)
        entry_snapshots = list(self.snapshots)
        entry_energy_history = list(self.energy_history)
        entry_energy_history_complete = bool(self.energy_history_complete)
        entry_contact_feature_path = dict(self.contact_feature_path)
        entry_contact_feature_path_complete = bool(self.contact_feature_path_complete)
        entry_contact_face_path = dict(self.contact_face_path)
        entry_contact_face_path_complete = bool(self.contact_face_path_complete)
        entry_loading = self._snapshot_loading_state()
        entry_contact_state = self._snapshot_contact_runtime()
        try:
            self._apply_loading(accepted)
            if accepted <= 1.0e-12 and not self.accepted_increments:
                self.execution_events.clear()
                self.state_transaction.initialize()
            else:
                if abs(self.state_transaction.accepted_factor - accepted) > 1.0e-12:
                    raise RuntimeError(
                        "Finite-strain J2 problem and material transaction "
                        "accepted factors differ; restore both through the "
                        "checkpoint lifecycle before resuming."
                    )
                self.state_transaction.prepare_resume()
            self._record_accepted_contact_features(accepted)
            self._record_accepted_contact_faces(accepted)
            self.snapshots.clear()
            self.snapshots.append(
                _load_snapshot(
                    len(self.accepted_increments),
                    accepted,
                    self.solution,
                    field_factory=lambda: (
                        self.solution,
                        self.state_transaction.snapshot_fields(),
                    ),
                )
            )
        except Exception as exc:
            self.solution.x.array[:] = entry_solution
            self.solution.x.scatter_forward()
            self.accepted_solution.x.array[:] = entry_accepted_solution
            self.accepted_solution.x.scatter_forward()
            self.state_transaction.restore_runtime_state(entry_runtime)
            self.execution_events[:] = entry_events
            self.snapshots[:] = entry_snapshots
            self.energy_history[:] = entry_energy_history
            self.energy_history_complete = entry_energy_history_complete
            self.contact_feature_path = entry_contact_feature_path
            self.contact_feature_path_complete = entry_contact_feature_path_complete
            self.contact_face_path = entry_contact_face_path
            self.contact_face_path_complete = entry_contact_face_path_complete
            self._restore_loading_state(entry_loading)
            self._restore_contact_runtime(entry_contact_state)
            self._record_failure(
                emit,
                f"initialization failed: {type(exc).__name__}: {exc}",
                target_factor=accepted,
            )
            raise
        del (
            entry_solution,
            entry_accepted_solution,
            entry_runtime,
            entry_events,
            entry_snapshots,
            entry_energy_history,
            entry_energy_history_complete,
            entry_contact_feature_path,
            entry_contact_feature_path_complete,
            entry_contact_face_path,
            entry_contact_face_path_complete,
            entry_loading,
            entry_contact_state,
        )
        emit(
            SolveEvent(
                "step_resumed" if accepted > 1.0e-12 else "step_started",
                self.name,
                step_number=self.step_number,
                incrementation=self.incrementation.summary()["kind"],
            )
        )
        proposed = (
            (
                self.incrementation.initial
                if self.next_increment_size is None
                else float(self.next_increment_size)
            )
            if isinstance(self.incrementation, step_controls.AutomaticIncrementation)
            else None
        )
        cutbacks = 0
        while accepted < selected_until - 1.0e-12:
            increment = len(self.accepted_increments) + 1
            if isinstance(self.incrementation, step_controls.AutomaticIncrementation):
                if len(self.accepted_increments) >= self.incrementation.max_increments:
                    message = "Finite-strain J2 reached max_increments"
                    self._record_failure(emit, message, target_factor=accepted)
                    raise RuntimeError(message + ".")
                target = min(selected_until, accepted + proposed)
                later_output = tuple(
                    value for value in self.output_factors if value > accepted + 1.0e-12
                )
                if later_output:
                    target = min(target, min(later_output))
                later_knots = tuple(
                    value for value in self.required_load_factors
                    if value > accepted + 1.0e-12
                )
                if later_knots:
                    target = min(target, min(later_knots))
            else:
                remaining = [
                    value
                    for value in self.incrementation.load_factors
                    if value > accepted + 1.0e-12
                ]
                if not remaining:
                    message = "Fixed finite-strain J2 path is incomplete"
                    self._record_failure(emit, message, target_factor=accepted)
                    raise RuntimeError(message + ".")
                target = min(selected_until, remaining[0])
            attempt = cutbacks + 1
            emit(
                SolveEvent(
                    "increment_started",
                    self.name,
                    step_number=self.step_number,
                    increment=increment,
                    attempt=attempt,
                    start_factor=accepted,
                    target_factor=target,
                )
            )
            boundary = self._snapshot_increment_boundary()
            rollback_proposed = proposed
            rollback_cutbacks = cutbacks
            loading_problem = None
            previous_displacement = self.solution.x.array.copy()
            previous_amplitude = float(self.amplitude(accepted))
            start_reaction_values = None
            start_external_force_values = None
            start_contact_duals = ()
            try:
                start_reaction_values = self._assembled_reaction_values()
                start_external_force_values = self._assembled_external_force_values()
                if (
                    self.contact_provider is not None
                    and self.contact_provider.has_prescribed_motion
                ):
                    start_contact_duals = self._contact_duals()
                self._apply_loading(target)
            except BaseException as exc:
                loading_problem = f"{type(exc).__name__}: {exc}"
            try:
                _raise_collective_transaction_problem(
                    self.solution.function_space.mesh.comm,
                    loading_problem,
                    context="finite-strain J2 loading update",
                )
            except BaseException as exc:
                self._restore_increment_boundary(boundary)
                proposed = rollback_proposed
                cutbacks = rollback_cutbacks
                self._record_failure(
                    emit,
                    f"loading update failed: {type(exc).__name__}: {exc}",
                    target_factor=target,
                )
                raise
            try:
                info = self._solve_increment(
                    increment=increment,
                    attempt=attempt,
                    start_factor=accepted,
                    target_factor=target,
                )
            except Exception as exc:
                self._restore_increment_boundary(boundary)
                proposed = rollback_proposed
                cutbacks = rollback_cutbacks
                self._record_failure(
                    emit,
                    f"increment evaluation failed: {type(exc).__name__}: {exc}",
                    target_factor=target,
                )
                raise
            limit = getattr(self.incrementation, "maximum_inelastic_increment", None)
            if (
                info.converged
                and limit is not None
                and info.maximum_plastic_increment > limit
            ):
                info = FiniteStrainPlasticityIncrementInfo(
                    **{
                        **info.as_dict(),
                        "converged": False,
                        "rejection_reason": (
                            "maximum equivalent plastic-strain increment "
                            f"{info.maximum_plastic_increment:.6g} exceeds {limit:.6g}"
                        ),
                    }
                )
            self.attempted_increments.append(info)
            if info.converged:
                finalization_problem = None
                try:
                    self.state_transaction.commit_increment(
                        start_factor=accepted,
                        target_factor=target,
                    )
                    self._record_energy(
                        target,
                        previous_displacement=previous_displacement,
                        start_reaction_values=start_reaction_values,
                        start_external_force_values=start_external_force_values,
                        previous_amplitude=previous_amplitude,
                        start_contact_duals=start_contact_duals,
                    )
                    if self.contact_provider is not None and hasattr(
                        self.contact_provider, "commit_accepted"
                    ):
                        self.contact_provider.commit_accepted()
                    self._record_accepted_contact_features(target)
                    self._record_accepted_contact_faces(target)
                    self.accepted_increments.append(info)
                    size = target - accepted
                    accepted = target
                    self.accepted_load_factor = target
                    cutbacks = 0
                    if isinstance(
                        self.incrementation, step_controls.AutomaticIncrementation
                    ):
                        proposed = step_controls._after_convergence(
                            self.incrementation, size, info.adaptation_iterations,
                            inelastic_increment=info.maximum_plastic_increment,
                        )
                        self.next_increment_size = proposed
                    save_by_increment = (
                        self.output_every is not None
                        and len(self.accepted_increments) % int(self.output_every) == 0
                    )
                    save_by_factor = any(
                        abs(target - value) <= 1.0e-12 for value in self.output_factors
                    )
                    if (
                        save_by_increment
                        or save_by_factor
                        or abs(target - selected_until) <= 1.0e-12
                    ):
                        self.snapshots.append(
                            _load_snapshot(
                                len(self.accepted_increments),
                                target,
                                self.solution,
                                solve_info=info,
                                field_factory=lambda: (
                                    self.solution,
                                    self.state_transaction.snapshot_fields(),
                                ),
                            )
                        )
                    emit(
                        SolveEvent(
                            "increment_converged",
                            self.name,
                            step_number=self.step_number,
                            increment=increment,
                            attempt=attempt,
                            start_factor=info.start_load_factor,
                            target_factor=target,
                            iteration=info.iterations,
                            residual_norm=info.residual_norm,
                            metrics={
                                "total_seconds": info.total_seconds,
                                "material_update_seconds": (
                                    info.material_update_seconds
                                ),
                                "residual_assembly_seconds": (
                                    info.residual_assembly_seconds
                                ),
                                "tangent_assembly_seconds": (
                                    info.tangent_assembly_seconds
                                ),
                                "linear_solve_seconds": info.linear_solve_seconds,
                                "line_search_seconds": info.line_search_seconds,
                                "line_search_evaluations": float(info.line_search_evaluations),
                                "linear_solve_calls": float(
                                    info.linear_solve_calls
                                ),
                                "linear_iterations": float(info.linear_iterations),
                                **({
                                    "normal_augmentations": float(info.normal_augmentations),
                                    "maximum_inner_newton_iterations": float(
                                        info.maximum_inner_newton_iterations
                                    ),
                                    "normal_acceleration_resets": float(
                                        info.normal_acceleration_resets
                                    ),
                                    "normal_accelerated_updates": float(sum(
                                        value != 1. for value in info.normal_relaxation_factors
                                    )),
                                } if info.maximum_inner_newton_iterations is not None else {}),
                            },
                        )
                    )
                except BaseException as exc:
                    finalization_problem = f"{type(exc).__name__}: {exc}"
                try:
                    _raise_collective_transaction_problem(
                        self.solution.function_space.mesh.comm,
                        finalization_problem,
                        context="finite-strain J2 accepted-state finalization",
                    )
                except BaseException as exc:
                    self._restore_increment_boundary(boundary)
                    accepted = self.accepted_load_factor
                    proposed = rollback_proposed
                    cutbacks = rollback_cutbacks
                    self._record_failure(
                        emit,
                        f"accepted-state finalization failed: {type(exc).__name__}: {exc}",
                        info=info,
                        target_factor=target,
                    )
                    raise
                checkpoint_problem = None
                try:
                    self._write_scheduled_checkpoint()
                except BaseException as exc:
                    checkpoint_problem = f"{type(exc).__name__}: {exc}"
                try:
                    _raise_collective_transaction_problem(
                        self.solution.function_space.mesh.comm,
                        checkpoint_problem,
                        context="finite-strain J2 checkpoint finalization",
                    )
                except BaseException as exc:
                    self._restore_increment_boundary(boundary)
                    accepted = self.accepted_load_factor
                    proposed = rollback_proposed
                    cutbacks = rollback_cutbacks
                    self._record_failure(
                        emit,
                        f"accepted-state finalization failed: "
                        f"{type(exc).__name__}: {exc}",
                        info=info,
                        target_factor=target,
                    )
                    raise
                continue

            # Roll back physical/publication state, not the explanation of
            # rejected provisional evaluations. Preserve only this attempt's
            # diagnostics; accepted output events still follow the boundary.
            previous_events = {id(event) for event in boundary["execution_events"]}
            rejected_trials = tuple(
                event for event in self.execution_events
                if event.kind == "trial_rejected" and id(event) not in previous_events
            )
            self._restore_increment_boundary(boundary)
            for event in rejected_trials:
                emit(event)
            self.attempted_increments.append(info)
            proposed = rollback_proposed
            cutbacks = rollback_cutbacks
            if not isinstance(
                self.incrementation, step_controls.AutomaticIncrementation
            ):
                message = f"fixed increment failed at load factor {target}"
                if info.rejection_reason:
                    message += f": {info.rejection_reason}"
                self._record_failure(emit, message, info=info, target_factor=target)
                raise RuntimeError(f"{self.name}: {message}.")
            cutbacks += 1
            proposed = self.incrementation.after_failure(target - accepted)
            self.next_increment_size = proposed
            if (
                cutbacks > self.incrementation.max_cutbacks
                or proposed < self.incrementation.minimum
            ):
                message = "automatic incrementation exhausted cutbacks"
                if info.rejection_reason:
                    message += f": {info.rejection_reason}"
                self._record_failure(emit, message, info=info, target_factor=target)
                raise RuntimeError(f"{self.name}: {message}.")
            emit(
                SolveEvent(
                    "increment_cutback",
                    self.name,
                    step_number=self.step_number,
                    increment=increment,
                    attempt=attempt,
                    start_factor=accepted,
                    target_factor=target,
                    iteration=info.iterations,
                    residual_norm=info.residual_norm,
                    next_increment=proposed,
                    message=info.rejection_reason or "",
                )
            )
        emit(
            SolveEvent(
                (
                    "step_completed"
                    if self.accepted_load_factor >= 1.0 - 1.0e-12
                    else "step_paused"
                ),
                self.name,
                step_number=self.step_number,
                increment=len(self.accepted_increments),
                attempt=len(self.attempted_increments),
                target_factor=self.accepted_load_factor,
            )
        )
        self.last_solve_info = FiniteStrainPlasticityPathInfo(
            tuple(self.accepted_increments),
            tuple(self.attempted_increments),
            self.incrementation,
        )
        return self.solution

    def _write_scheduled_checkpoint(self) -> None:
        policy = self.checkpoint_policy
        if policy is None:
            return
        increment = len(self.accepted_increments)
        due = increment % int(policy.every) == 0
        due = due or (bool(policy.final) and self.accepted_load_factor >= 1.0 - 1.0e-12)
        if not due:
            return
        path = self.save_checkpoint(
            policy.path(step_name=self.name, increment=increment),
            portable=bool(policy.portable),
        )
        from ..results import CheckpointRecord

        portable = (
            bool(policy.portable) or self.solution.function_space.mesh.comm.size > 1
        )
        record = CheckpointRecord(
            name=f"{self.name}_checkpoint_{increment}",
            path=path,
            schema=(
                "agentfem.finite-strain-j2-standard-checkpoint.v2"
                if portable
                else "agentfem.finite-strain-j2-standard-checkpoint.v1"
            ),
            step_name=self.name,
            coordinate_name="load_factor",
            coordinate_value=self.accepted_load_factor,
            portable=portable,
            metadata={"role": "scheduled_checkpoint"},
        )
        self.checkpoints.append(record)
        if not portable:
            record.write_manifest()
        from .._nonlinear_problems import _prune_affine_checkpoints

        _prune_affine_checkpoints(self)

    def _checkpoint_identity(self) -> dict[str, object]:
        from ..checkpointing import function_partition_identity

        identity = {
            "step_name": self.name,
            "procedure": (None if self.procedure is None else self.procedure.summary()),
            "material": self.material.summary(),
            "state_schema": self.response.state.state_schema.summary(),
            "incrementation": self.incrementation.summary(),
            "amplitude": self.amplitude.summary(),
            "quadrature_degree": self.quadrature_degree,
            "constraints": self.constraint_identity,
            "prescribed_value_path": self.value_path.summary(),
            "external_load": self.load_identity,
            "follower_loads": bool(self.follower_loads),
            "solver": self.solver_options.summary(),
            "solution": function_partition_identity(self.solution),
        }
        if self.contact_provider is not None:
            identity["contact"] = self.contact_provider.summary()
        return identity

    def _snapshot_checkpoint_restore_boundary(self) -> dict[str, object]:
        """Capture all mutable state before reading an external checkpoint."""

        return {
            "solution": self.solution.x.array.copy(),
            "accepted_solution": self.accepted_solution.x.array.copy(),
            "transaction": self.state_transaction.snapshot_runtime_state(),
            "accepted_load_factor": float(self.accepted_load_factor),
            "accepted_increments": list(self.accepted_increments),
            "attempted_increments": list(self.attempted_increments),
            "next_increment_size": self.next_increment_size,
            "execution_events": list(self.execution_events),
            "energy_history": list(self.energy_history),
            "energy_history_complete": bool(self.energy_history_complete),
            "contact_feature_path": dict(self.contact_feature_path),
            "contact_feature_path_complete": bool(self.contact_feature_path_complete),
            "contact_face_path": dict(self.contact_face_path),
            "contact_face_path_complete": bool(self.contact_face_path_complete),
            "last_solve_info": self.last_solve_info,
            "snapshots": list(self.snapshots),
            "checkpoints": list(self.checkpoints),
            "loading": self._snapshot_loading_state(),
            "contact_runtime_state": self._snapshot_contact_runtime(),
        }

    def _restore_checkpoint_restore_boundary(
        self,
        boundary: dict[str, object],
    ) -> None:
        """Undo a failed serial or portable checkpoint restore."""

        self.solution.x.array[:] = boundary["solution"]
        self.solution.x.scatter_forward()
        self.accepted_solution.x.array[:] = boundary["accepted_solution"]
        self.accepted_solution.x.scatter_forward()
        self.state_transaction.restore_runtime_state(boundary["transaction"])
        self.accepted_load_factor = float(boundary["accepted_load_factor"])
        self.accepted_increments[:] = boundary["accepted_increments"]
        self.attempted_increments[:] = boundary["attempted_increments"]
        self.next_increment_size = boundary["next_increment_size"]
        self.execution_events[:] = boundary["execution_events"]
        self.energy_history[:] = boundary["energy_history"]
        self.energy_history_complete = bool(boundary["energy_history_complete"])
        self.contact_feature_path = dict(boundary["contact_feature_path"])
        self.contact_feature_path_complete = bool(
            boundary["contact_feature_path_complete"]
        )
        self.contact_face_path = dict(boundary["contact_face_path"])
        self.contact_face_path_complete = bool(boundary["contact_face_path_complete"])
        self.last_solve_info = boundary["last_solve_info"]
        self.snapshots[:] = boundary["snapshots"]
        self.checkpoints[:] = boundary["checkpoints"]
        self._restore_loading_state(boundary["loading"])
        self._restore_contact_runtime(boundary["contact_runtime_state"])

    def save_checkpoint(self, path, *, portable: bool | None = None) -> Path:
        """Save the accepted global and material state."""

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
            self.accepted_solution.x.array,
            rtol=0.0,
            atol=1.0e-12,
        ):
            local_problem = "Checkpointing is permitted only when U equals U_ACCEPTED."
        _raise_collective_transaction_problem(
            comm,
            local_problem,
            context="finite-strain J2 checkpoint precondition",
        )
        if self.contact_provider is not None and hasattr(
            self.contact_provider, "validate_accepted_configuration"
        ):
            self.contact_provider.validate_accepted_configuration()
        feature_path = _validate_contact_feature_path(
            self.contact_feature_path,
            accepted_factor=self.accepted_load_factor,
            accepted_count=len(self.accepted_increments),
            complete=self.contact_feature_path_complete,
        )
        if self.contact_feature_path_complete and set(feature_path) != set(
            self._feature_path_pair_names()
        ):
            raise ValueError("Contact feature path pair coverage differs.")
        face_path = _validate_contact_face_path(
            self.contact_face_path,
            accepted_factor=self.accepted_load_factor,
            accepted_count=len(self.accepted_increments),
            complete=self.contact_face_path_complete,
        )
        if self.contact_face_path_complete and set(face_path) != set(
            self._face_path_pair_names()
        ):
            raise ValueError("Contact face path pair coverage differs.")
        selected_portable = comm.size != 1 if portable is None else bool(portable)
        if selected_portable:
            if self.contact_provider is not None and not getattr(
                self.contact_provider, "distributed_checkpoint_supported", False,
            ):
                raise NotImplementedError(
                    "Portable restart of the combined J2/plane-contact Step "
                    "has not been validated; use a serial checkpoint."
                )
            return self._save_portable_checkpoint(path)
        if comm.size != 1:
            raise ValueError("Distributed checkpoints require portable=True.")
        from ..checkpointing import atomic_savez

        selected = Path(path)
        if selected.suffix != ".npz":
            selected = selected.with_suffix(".npz")
        snapshot = self.response.snapshot()
        self._validate_normal_work_history(
            self.energy_history, self.accepted_increments, self.energy_history_complete,
        )
        contact_state = (
            self.contact_provider.snapshot_accepted_state()
            if self.contact_provider is not None
            and hasattr(self.contact_provider, "snapshot_accepted_state")
            else None
        )
        atomic_savez(
            selected,
            schema="agentfem.finite-strain-j2-standard-checkpoint.v1",
            identity=json.dumps(self._checkpoint_identity(), sort_keys=True),
            solution=self.solution.x.array,
            accepted_solution=self.accepted_solution.x.array,
            accepted_load_factor=self.accepted_load_factor,
            state_names=json.dumps(tuple(snapshot)),
            **snapshot,
            accepted_increments=json.dumps(
                [item.as_dict() for item in self.accepted_increments]
            ),
            attempted_increments=json.dumps(
                [item.as_dict() for item in self.attempted_increments]
            ),
            execution_events=json.dumps(
                [item.as_dict() for item in self.execution_events]
            ),
            energy_history=json.dumps(
                [item.as_dict() for item in self.energy_history]
            ),
            energy_history_complete=bool(self.energy_history_complete),
            contact_feature_path=json.dumps(feature_path, sort_keys=True),
            contact_feature_path_complete=bool(self.contact_feature_path_complete),
            contact_face_path=json.dumps(face_path, sort_keys=True),
            contact_face_path_complete=bool(self.contact_face_path_complete),
            next_increment_size=(
                np.nan if self.next_increment_size is None else self.next_increment_size
            ),
            **(
                {"contact_state": json.dumps(contact_state, sort_keys=True)}
                if contact_state is not None else {}
            ),
        )
        return selected

    def load_checkpoint(self, path) -> None:
        """Restore a serial or cross-partition portable checkpoint."""

        selected = Path(path)
        comm = self.solution.function_space.mesh.comm
        if selected.suffix == ".json" or selected.name.endswith(".checkpoint.json"):
            if self.contact_provider is not None and not getattr(
                self.contact_provider, "distributed_checkpoint_supported", False,
            ):
                raise NotImplementedError(
                    "Portable restart of the combined J2/plane-contact Step "
                    "has not been validated; use a serial checkpoint."
                )
            envelope = None
            if comm.rank == 0:
                try:
                    envelope = {
                        "payload": json.loads(selected.read_text(encoding="utf-8")),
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
                    "Finite-strain J2 checkpoint manifest read failed: "
                    f"{envelope['error']}"
                )
            payload = envelope["payload"]
            schema = payload.get("schema")
            if schema == "agentfem.finite-strain-j2-standard-checkpoint.v2":
                self._load_portable_checkpoint(selected, payload)
                return
            if schema == "agentfem.finite-strain-j2-experimental-checkpoint.v2":
                raise ValueError(
                    "Legacy experimental finite-strain J2 checkpoints do not "
                    "contain the complete constraint, load, procedure, and "
                    "solver identity required by the public workflow. Re-run "
                    "from a declared model and write the standard v2 schema."
                )
            raise ValueError("Unsupported finite-strain J2 checkpoint schema.")
        if comm.size != 1:
            raise ValueError(
                "This finite-strain J2 checkpoint is partition-bound; use the "
                "portable v2 manifest for distributed restore."
            )
        with np.load(selected, allow_pickle=False) as data:
            schema = str(data["schema"])
            if schema == "agentfem.finite-strain-j2-experimental-checkpoint.v1":
                raise ValueError(
                    "Legacy experimental finite-strain J2 checkpoints do not "
                    "contain the complete scientific identity required by the "
                    "public workflow. Re-run from a declared model and write "
                    "the standard v1 or portable v2 schema."
                )
            if schema != "agentfem.finite-strain-j2-standard-checkpoint.v1":
                raise ValueError("Unsupported finite-strain J2 checkpoint schema.")
            stored_identity = json.loads(str(data["identity"]))
            current_identity = json.loads(
                json.dumps(self._checkpoint_identity(), sort_keys=True)
            )
            if stored_identity != current_identity:
                raise ValueError(
                    "Finite-strain J2 checkpoint material, state, loading, "
                    "contact, increment control, or function layout identity differs."
                )
            solution = np.asarray(data["solution"]).copy()
            accepted_solution = np.asarray(data["accepted_solution"]).copy()
            if (
                solution.size != self.solution.x.array.size
                or accepted_solution.size != self.accepted_solution.x.array.size
            ):
                raise ValueError("Finite-strain J2 checkpoint dof layout differs.")
            state_names = tuple(json.loads(str(data["state_names"])))
            if state_names != tuple(self.response.state.transaction.names):
                raise ValueError("Finite-strain J2 checkpoint state names differ.")
            state = {name: np.asarray(data[name]).copy() for name in state_names}
            coordinate = float(data["accepted_load_factor"])
            accepted = [
                FiniteStrainPlasticityIncrementInfo.from_dict(item)
                for item in json.loads(str(data["accepted_increments"]))
            ]
            attempted = [
                FiniteStrainPlasticityIncrementInfo.from_dict(item)
                for item in json.loads(str(data["attempted_increments"]))
            ]
            events = [
                SolveEvent.from_dict(item)
                for item in json.loads(str(data["execution_events"]))
            ]
            if "energy_history" in data:
                energy_history = [
                    FiniteStrainJ2EnergyFrame.from_dict(item)
                    for item in json.loads(str(data["energy_history"]))
                ]
                energy_history_complete = bool(data["energy_history_complete"])
            else:
                energy_history = []
                energy_history_complete = abs(coordinate) <= 1.0e-12
            size = float(data["next_increment_size"])
            contact_state = (
                json.loads(str(data["contact_state"]))
                if "contact_state" in data else None
            )
            has_feature_path = "contact_feature_path" in data
            feature_path_complete = (
                bool(data["contact_feature_path_complete"])
                if has_feature_path else False
            )
            feature_path = _validate_contact_feature_path(
                json.loads(str(data["contact_feature_path"]))
                if has_feature_path else {},
                accepted_factor=coordinate,
                accepted_count=len(accepted),
                complete=feature_path_complete,
            )
            has_face_path = "contact_face_path" in data
            face_path_complete = (
                bool(data["contact_face_path_complete"])
                if has_face_path else False
            )
            face_path = _validate_contact_face_path(
                json.loads(str(data["contact_face_path"]))
                if has_face_path else {},
                accepted_factor=coordinate,
                accepted_count=len(accepted),
                complete=face_path_complete,
            )
        if feature_path_complete and set(feature_path) != set(
            self._feature_path_pair_names()
        ):
            raise ValueError("Contact feature path checkpoint pair coverage differs.")
        if face_path_complete and set(face_path) != set(
            self._face_path_pair_names()
        ):
            raise ValueError("Contact face path checkpoint pair coverage differs.")
        needs_contact_state = any(
            getattr(provider, "friction_state", None) is not None
            or getattr(provider, "requires_accepted_state", False)
            for provider in self._contact_providers()
        )
        if needs_contact_state != (contact_state is not None):
            raise ValueError(
                "Finite-strain J2 checkpoint contact State presence differs."
            )
        self._validate_normal_work_history(energy_history, accepted, energy_history_complete)
        if not np.allclose(solution, accepted_solution, rtol=0.0, atol=1.0e-12):
            raise ValueError("Finite-strain J2 checkpoint U and U_ACCEPTED differ.")
        if accepted:
            if abs(accepted[-1].load_factor - coordinate) > 1.0e-12:
                raise ValueError(
                    "Finite-strain J2 checkpoint coordinate and accepted "
                    "history disagree."
                )
        elif abs(coordinate) > 1.0e-12:
            raise ValueError(
                "A nonzero finite-strain J2 checkpoint requires accepted history."
            )
        boundary = self._snapshot_checkpoint_restore_boundary()
        try:
            self.solution.x.array[:] = solution
            self.solution.x.scatter_forward()
            self.accepted_solution.x.array[:] = accepted_solution
            self.accepted_solution.x.scatter_forward()
            self.response.restore(state)
            self.accepted_load_factor = coordinate
            self.state_transaction.accepted_factor = coordinate
            self.accepted_increments[:] = accepted
            self.attempted_increments[:] = attempted
            self.next_increment_size = size if np.isfinite(size) else None
            self.execution_events[:] = events
            self.energy_history[:] = energy_history
            self.energy_history_complete = energy_history_complete
            self.contact_feature_path = feature_path
            self.contact_feature_path_complete = feature_path_complete
            self.contact_face_path = face_path
            self.contact_face_path_complete = face_path_complete
            self.last_solve_info = FiniteStrainPlasticityPathInfo(
                tuple(accepted),
                tuple(attempted),
                self.incrementation,
            )
            self._apply_loading(coordinate)
            if needs_contact_state:
                self.contact_provider.restore_accepted_state(contact_state)
                self.contact_provider.validate_accepted_configuration()
            self.state_transaction.prepare_resume()
        except Exception:
            self._restore_checkpoint_restore_boundary(boundary)
            raise
        from ..results import CheckpointRecord

        self.checkpoints.append(
            CheckpointRecord(
                name=f"{self.name}_restart_{len(accepted)}",
                path=selected,
                schema="agentfem.finite-strain-j2-standard-checkpoint.v1",
                step_name=self.name,
                coordinate_name="load_factor",
                coordinate_value=coordinate,
                portable=False,
                metadata={"role": "restart_source"},
            )
        )

    def _portable_checkpoint_identity(self) -> dict[str, object]:
        from ..checkpointing import function_portable_identity

        nodal_state = self.state_transaction.portable_nodal_state()
        solution_identity = (
            function_portable_identity(self.solution)
            if nodal_state is None
            else {
                name: function_portable_identity(function)
                for name, function in nodal_state.items()
            }
        )
        identity = {
            "step_name": self.name,
            "procedure": (None if self.procedure is None else self.procedure.summary()),
            "material": self.material.summary(),
            "state_schema": self.response.state.state_schema.summary(),
            "incrementation": self.incrementation.summary(),
            "amplitude": self.amplitude.summary(),
            "quadrature_degree": self.quadrature_degree,
            "constraints": self.constraint_identity,
            "prescribed_value_path": self.value_path.summary(),
            "external_load": self.load_identity,
            "follower_loads": bool(self.follower_loads),
            "solver": self.solver_options.summary(),
            "solution": solution_identity,
        }
        if self.contact_provider is not None:
            identity["contact"] = self.contact_provider.summary()
        return identity

    def _portable_checkpoint_nodal_state(self) -> dict[str, object]:
        """Return standalone nodal fields owned by the checkpoint boundary."""

        mixed_state = self.state_transaction.portable_nodal_state()
        if mixed_state is not None:
            return dict(mixed_state)
        return {"U": self.solution, "U_ACCEPTED": self.accepted_solution}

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
        bundle = save_portable_state_bundle(
            manifest,
            state=self._portable_checkpoint_nodal_state(),
        )
        quadrature = self.response.state.save(
            manifest.with_name(f"{selected.name}.{bundle['generation']}.quadrature"),
            material=self.material,
        )
        comm = self.solution.function_space.mesh.comm
        payload = {
            "schema": "agentfem.finite-strain-j2-standard-checkpoint.v2",
            "identity": self._portable_checkpoint_identity(),
            "coordinate": self.accepted_load_factor,
            "nodal_state": bundle["record"],
            "nodal_identity": bundle["identities"],
            "quadrature_state": checkpoint_file_record(quadrature),
            "accepted_increments": [
                item.as_dict() for item in self.accepted_increments
            ],
            "attempted_increments": [
                item.as_dict() for item in self.attempted_increments
            ],
            "execution_events": [item.as_dict() for item in self.execution_events],
            "energy_history": [item.as_dict() for item in self.energy_history],
            "energy_history_complete": bool(self.energy_history_complete),
            "next_increment_size": self.next_increment_size,
            "writer_rank_count": int(comm.size),
        }
        error = None
        if comm.rank == 0:
            try:
                atomic_write_text(
                    manifest,
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(
                f"Finite-strain J2 checkpoint manifest write failed: {error}"
            )
        comm.barrier()
        return manifest

    def _load_portable_checkpoint(self, manifest: Path, payload: dict) -> None:
        from ..checkpointing import (
            load_portable_state_bundle,
            validate_checkpoint_record,
        )

        comm = self.solution.function_space.mesh.comm
        current = json.loads(
            json.dumps(self._portable_checkpoint_identity(), sort_keys=True)
        )
        if payload.get("identity") != current:
            raise ValueError(
                "Portable finite-strain J2 checkpoint scientific identity differs."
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
                "Finite-strain J2 checkpoint payload validation failed: "
                f"{validation['error']}"
            )

        parsed_problem = None
        accepted = attempted = events = energy_history = None
        energy_history_complete = False
        coordinate = None
        try:
            coordinate = float(payload["coordinate"])
            accepted = [
                FiniteStrainPlasticityIncrementInfo.from_dict(item)
                for item in payload["accepted_increments"]
            ]
            attempted = [
                FiniteStrainPlasticityIncrementInfo.from_dict(item)
                for item in payload["attempted_increments"]
            ]
            events = [
                SolveEvent.from_dict(item) for item in payload["execution_events"]
            ]
            energy_history = [
                FiniteStrainJ2EnergyFrame.from_dict(item)
                for item in payload.get("energy_history", ())
            ]
            energy_history_complete = bool(
                payload.get("energy_history_complete", abs(coordinate) <= 1.0e-12)
            )
            if accepted:
                if abs(accepted[-1].load_factor - coordinate) > 1.0e-12:
                    raise ValueError(
                        "checkpoint coordinate and accepted history disagree"
                    )
            elif abs(coordinate) > 1.0e-12:
                raise ValueError("a nonzero checkpoint requires accepted history")
        except Exception as exc:
            parsed_problem = f"{type(exc).__name__}: {exc}"
        _raise_collective_transaction_problem(
            comm,
            parsed_problem,
            context="finite-strain J2 checkpoint history validation",
        )

        boundary = self._snapshot_checkpoint_restore_boundary()
        try:
            load_problem = None
            try:
                nodal_state = self._portable_checkpoint_nodal_state()
                load_portable_state_bundle(
                    manifest,
                    state=nodal_state,
                    record=payload["nodal_state"],
                    identities=payload["nodal_identity"],
                )
                if self.state_transaction.pressure_evaluator is not None:
                    self.state_transaction.restore_portable_nodal_state(
                        nodal_state
                    )
                self.response.state.load(
                    Path(validation["quadrature_path"]),
                    material=self.material,
                )
            except Exception as exc:
                load_problem = f"{type(exc).__name__}: {exc}"
            _raise_collective_transaction_problem(
                comm,
                load_problem,
                context="finite-strain J2 checkpoint state restore",
            )
            local_equal = np.allclose(
                self.solution.x.array,
                self.accepted_solution.x.array,
                rtol=0.0,
                atol=1.0e-12,
            )
            if not comm.allreduce(bool(local_equal), op=MPI.LAND):
                raise ValueError("Finite-strain J2 checkpoint U and U_ACCEPTED differ.")
            self.accepted_load_factor = coordinate
            self.state_transaction.accepted_factor = coordinate
            self.accepted_increments[:] = accepted
            self.attempted_increments[:] = attempted
            self.next_increment_size = payload.get("next_increment_size")
            self.execution_events[:] = events
            self.energy_history[:] = energy_history
            self.energy_history_complete = energy_history_complete
            self.last_solve_info = FiniteStrainPlasticityPathInfo(
                tuple(accepted),
                tuple(attempted),
                self.incrementation,
            )
            loading_problem = None
            try:
                self._apply_loading(coordinate)
            except Exception as exc:
                loading_problem = f"{type(exc).__name__}: {exc}"
            _raise_collective_transaction_problem(
                comm,
                loading_problem,
                context="finite-strain J2 checkpoint loading restore",
            )
            self.state_transaction.prepare_resume()
        except Exception:
            self._restore_checkpoint_restore_boundary(boundary)
            raise

        from ..results import CheckpointRecord

        self.checkpoints.append(
            CheckpointRecord(
                name=f"{self.name}_restart_{len(accepted)}",
                path=manifest,
                schema=payload["schema"],
                step_name=self.name,
                coordinate_name="load_factor",
                coordinate_value=coordinate,
                portable=True,
                metadata={
                    "writer_rank_count": payload.get("writer_rank_count"),
                    "reader_rank_count": int(comm.size),
                    "restart_mode": "portable_coordinate_and_cell_keyed_state",
                    "role": "restart_source",
                },
            )
        )

    def reaction_field(self, *, name: str = "RF"):
        """Return the accepted full-space residual as a nodal reaction field."""

        self.state_transaction.refresh_trial(
            start_factor=self.accepted_load_factor,
            target_factor=self.accepted_load_factor,
        )
        return self._full_residual_reaction_field(name=name)

    def solve_result(
        self,
        *,
        output=None,
        fields=(),
        strict_output: bool = False,
        metadata=None,
    ):
        """Solve and complete the common stateful nonlinear result lifecycle."""

        from ..results import add_execution_trace, complete_result, from_solution

        solution = self.solve()
        result = from_solution(
            solution,
            name=self.name,
            metadata={
                "problem": self.summary(),
                "solve": self.last_solve_info.as_dict(),
                "state": self.state_transaction.summary(),
            },
        )
        transaction_fields = tuple(self.state_transaction.populate_result(result) or ())
        reaction = self.reaction_field()
        result.add_field(
            "RF",
            reaction,
            location="nodes",
            description=(
                "Accepted full-space residual; constrained entries are nodal "
                "reactions under the declared strong boundary conditions."
            ),
            processing={
                "method": "assembled_total_lagrangian_residual",
                "representation": "nodal_vector",
                "postprocessed": True,
            },
        )
        if self.contact_provider is not None:
            from .. import constraints as constraint_api

            providers = self._contact_providers()
            duals = tuple(item.dual_evidence(self) for item in providers)
            pair_work = (
                dict(self.energy_history[-1].pair_tool_work)
                if self.energy_history else {}
            )
            if not pair_work and len(providers) == 1 and self.energy_history:
                pair_work[providers[0].name] = self.energy_history[-1].tool_work
            work_records = tuple(
                constraint_api.constraint_work(
                    item,
                    value=pair_work.get(item.name, 0.0),
                    integration=(
                        "accepted_force_coordinate_trapezoidal"
                        if item.has_prescribed_motion
                        else "fixed_rigid_surface_zero_coordinate"
                    ),
                    sample_count=len(self.accepted_increments) + 1,
                    role="contact_constraint",
                    source=(
                        "rigid_obstacle_penalty_potential"
                        if getattr(item, "physical_contact_potential_available", True)
                        else "constant_normal_plane_augmentation"
                    ),
                )
                for item in providers
            )
            result.metadata["constraint_duals"] = tuple(
                item.summary() for item in duals
            )
            result.metadata["constraint_work_evidence"] = tuple(
                item.summary() for item in work_records
            )
            result.metadata["constraint_balance_contract"] = (
                constraint_api.constraint_balance_contract(
                    self.constraint_assets,
                    provider_duals=duals,
                    provider_work=work_records,
                )
            )
            point_records = []
            face_records = []
            for provider, dual in zip(providers, duals, strict=True):
                if dual.distribution is not None:
                    result.add_field(
                        dual.distribution.name,
                        dual.distribution,
                        location="nodes",
                        description="Converged provider-owned rigid contact force.",
                        processing={
                            "source": dual.source,
                            "constraint": dual.constraint_name,
                            "method": "provider_dual_reaction_distribution",
                        },
                    )
                if getattr(provider, "physical_contact_potential_available", True):
                    result.add_quantity(
                        f"{dual.constraint_name}_contact_energy",
                        (
                            float(self.solution.function_space.mesh.comm.allreduce(
                                provider.evaluate().potential_energy, op=MPI.SUM,
                            ))
                            if self._uses_implicit_rigid_contact()
                            else self._contact_potential()
                        ),
                        kind="diagnostic",
                    )
                result.add_quantity(
                    f"{dual.constraint_name}_reaction_resultant",
                    dual.resultant,
                    kind="diagnostic",
                )
                if self._uses_implicit_rigid_contact():
                    if hasattr(provider, "current_face_diagnostics"):
                        face_evidence = provider.current_face_diagnostics()
                        face_records.append({
                            "constraint": dual.constraint_name, **face_evidence,
                        })
                        result.add_quantity(
                            f"{dual.constraint_name}_active_reference_area",
                            sum(face_evidence["active_reference_areas"]),
                            kind="diagnostic",
                            description=(
                                "Certified active P1 boundary-face reference area; "
                                "not a sampled point count or pressure field."
                            ),
                        )
                        initial = face_evidence["initial_contact"]
                        if initial is not None:
                            result.add_quantity(
                                f"{dual.constraint_name}_initial_maximum_penetration_bound",
                                initial["maximum_penetration_bound"],
                                kind="diagnostic",
                                description=(
                                    "Certified closed-solid reference-face initial "
                                    "penetration bound."
                                ),
                            )
                        continue
                    point_evidence = provider.current_point_diagnostics()
                    point_records.append({
                        "constraint": dual.constraint_name, **point_evidence,
                    })
                    for name in (
                        "active_point_count", "active_reference_area",
                        "maximum_pressure", "maximum_penetration",
                    ):
                        result.add_quantity(
                            f"{dual.constraint_name}_{name}",
                            point_evidence[name],
                            kind="diagnostic",
                        )
                    initial = point_evidence["initial_contact"]
                    result.add_quantity(
                        f"{dual.constraint_name}_initial_maximum_penetration",
                        initial["maximum_penetration"],
                        kind="diagnostic",
                        description=(
                            "Reference-trace sampled initial overlap; no mesh "
                            "or rigid tool adjustment was applied."
                        ),
                    )
                    if initial["face_wise_bound_certified"]:
                        result.add_quantity(
                            f"{dual.constraint_name}_initial_maximum_penetration_bound",
                            initial["maximum_penetration_bound"],
                            kind="diagnostic",
                            description=(
                                "Certified face-wise initial penetration bound "
                                "for an admitted first-order rigid geometry; "
                                "see the recorded bound method."
                            ),
                        )
                    if "sampled_mixed_feature_slave_faces" in point_evidence:
                        result.add_quantity(
                            f"{dual.constraint_name}_sampled_mixed_feature_slave_faces",
                            point_evidence["sampled_mixed_feature_slave_faces"],
                            kind="diagnostic",
                            description=(
                                "Observed mixed-feature slave faces at accepted "
                                "quadrature; not a certified transition integral."
                            ),
                        )
                    if "active_feature_counts" in point_evidence:
                        for feature in ("face", "edge", "vertex"):
                            result.add_quantity(
                                f"{dual.constraint_name}_active_{feature}_points",
                                point_evidence["active_feature_counts"][feature],
                                kind="diagnostic",
                                description=(
                                    "Sampled active contact points at the final "
                                    f"accepted configuration on a physical {feature} "
                                    "of the rigid tool; not a whole-face or "
                                    "whole-path coverage certificate."
                                ),
                            )
            if point_records:
                result.metadata["rigid_contact_point_diagnostics"] = (
                    point_records[0] if len(point_records) == 1
                    else tuple(point_records)
                )
                if self._feature_path_pair_names():
                    result.metadata["rigid_contact_feature_path"] = {
                        "schema": "agentfem.contact-feature-path.v1",
                        "complete": bool(self.contact_feature_path_complete),
                        "accepted_station_count": len(self.accepted_increments) + 1,
                        "pairs": tuple(
                            self.contact_feature_path[name].copy()
                            for name in self._feature_path_pair_names()
                            if name in self.contact_feature_path
                        ),
                    }
            if face_records:
                result.metadata["rigid_contact_face_diagnostics"] = (
                    face_records[0] if len(face_records) == 1
                    else tuple(face_records)
                )
                result.metadata["rigid_contact_face_path"] = {
                    "schema": "agentfem.contact-face-path.v1",
                    "complete": bool(self.contact_face_path_complete),
                    "accepted_station_count": len(self.accepted_increments) + 1,
                    "pairs": tuple(
                        self.contact_face_path[name].copy()
                        for name in self._face_path_pair_names()
                        if name in self.contact_face_path
                    ),
                }
        has_friction = any(
            getattr(provider, "friction_state", None) is not None
            for provider in self._contact_providers()
        )
        for selected in fields:
            function = getattr(selected, "value", selected)
            result.add_field(
                getattr(function, "name", type(function).__name__),
                function,
            )
        factors = np.asarray(
            [0.0, *(item.load_factor for item in self.accepted_increments)],
            dtype=float,
        )
        result.add_history(
            "load_amplitude",
            factors,
            np.asarray([self.amplitude(value) for value in factors], dtype=float),
            abscissa_name="load_factor",
            abscissa_unit="1",
            description="Resolved dimensionless loading amplitude.",
        )
        result.add_history(
            "newton_iterations",
            factors,
            np.asarray(
                [0, *(item.iterations for item in self.accepted_increments)],
                dtype=float,
            ),
            abscissa_name="load_factor",
            abscissa_unit="1",
            description="Newton iterations for each accepted increment.",
        )
        result.add_history(
            "newton_residual",
            factors,
            np.asarray(
                [0.0, *(item.residual_norm for item in self.accepted_increments)],
                dtype=float,
            ),
            abscissa_name="load_factor",
            abscissa_unit="1",
            description="Accepted full-space nonlinear residual norm.",
        )
        result.add_history(
            "increment_size",
            factors,
            np.asarray(
                [
                    0.0,
                    *(
                        item.load_factor - item.start_load_factor
                        for item in self.accepted_increments
                    ),
                ],
                dtype=float,
            ),
            abscissa_name="load_factor",
            abscissa_unit="1",
            description="Accepted normalized load increment size.",
        )
        has_normal_work = any(hasattr(item, "normal_work_increment")
                              for item in self._contact_providers())
        if self.energy_history_complete and self.energy_history:
            energy_factors = np.asarray(
                [item.load_factor for item in self.energy_history],
                dtype=float,
            )
            result.add_histories(
                energy_factors,
                {
                    "stored_energy": [
                        item.stored_energy for item in self.energy_history
                    ],
                    **(
                        {"contact_potential": [
                            item.contact_potential for item in self.energy_history
                        ]}
                        if self.contact_provider is not None and not has_normal_work
                        else {}
                    ),
                    **(
                        {"tool_work": [
                            item.tool_work for item in self.energy_history
                        ]}
                        if self.contact_provider is not None
                        and self.contact_provider.has_prescribed_motion
                        else {}
                    ),
                    "plastic_dissipation": [
                        item.plastic_dissipation for item in self.energy_history
                    ],
                    **(
                        {
                            "friction_dissipation": [
                                item.friction_dissipation for item in self.energy_history
                            ],
                            "friction_separation_release": [
                                item.friction_separation_release
                                for item in self.energy_history
                            ],
                        }
                        if has_friction else {}
                    ),
                    "internal_energy": [
                        item.internal_energy for item in self.energy_history
                    ],
                    "natural_load_work": [
                        item.natural_load_work for item in self.energy_history
                    ],
                    "prescribed_motion_work": [
                        item.prescribed_motion_work for item in self.energy_history
                    ],
                    "external_work": [
                        item.external_work for item in self.energy_history
                    ],
                    "mechanical_energy_residual": [
                        item.mechanical_energy_residual
                        for item in self.energy_history
                    ],
                },
                abscissa_name="load_factor",
                abscissa_unit="1",
                descriptions={
                    "stored_energy": (
                        "Accepted total recoverable elastic and hardening energy."
                    ),
                    **(
                        {"contact_potential": (
                            "Accepted recoverable normal and, when declared, "
                            "tangential contact penalty potential."
                        )}
                        if self.contact_provider is not None and not has_normal_work
                        else {}
                    ),
                    **(
                        {"tool_work": (
                            "Accepted-path generalized rigid-tool force times "
                            "prescribed translation and rotation."
                        )}
                        if self.contact_provider is not None
                        and self.contact_provider.has_prescribed_motion
                        else {}
                    ),
                    "plastic_dissipation": (
                        "Accepted cumulative irrecoverable plastic dissipation."
                    ),
                    **(
                        {
                            "friction_dissipation": (
                                "Accepted cumulative Coulomb sliding dissipation."
                            ),
                            "friction_separation_release": (
                                "Cumulative numerical tangential penalty-energy "
                                "release on contact opening; not physical dissipation."
                            ),
                        }
                        if has_friction else {}
                    ),
                    "internal_energy": (
                        "Material stored energy and plastic dissipation plus "
                        "declared recoverable contact potential and, when "
                        "present, separate friction and release channels."
                    ),
                    "natural_load_work": (
                        "Accepted-path trapezoidal work of natural loads, using "
                        "the actual load vector at both accepted endpoints."
                    ),
                    "prescribed_motion_work": (
                        "Accepted-path trapezoidal reaction work of strong "
                        "prescribed motion."
                    ),
                    "external_work": (
                        "Natural-load, strong prescribed-motion and rigid-tool "
                        "path work."
                    ),
                    "mechanical_energy_residual": (
                        "Accepted trapezoidal external work minus recorded "
                        "material and contact energy channels; not an exact "
                        "general first-law identity."
                    ),
                },
            )
            last_energy = self.energy_history[-1]
            scale = max(
                abs(last_energy.external_work),
                abs(last_energy.internal_energy),
                1.0e-30,
            )
            result.add_quantities(
                {
                    "mechanical_energy_residual": (
                        last_energy.mechanical_energy_residual
                    ),
                    "relative_mechanical_energy_residual": (
                        abs(last_energy.mechanical_energy_residual) / scale
                    ),
                },
                kind="verification",
            )
            if has_normal_work:
                normal_channels = {
                    "normal_contact_work": (
                        "Signed numerical relative normal work from accepted pressure/gap endpoints; "
                        "tool work is accounted in external_work separately. Not stored energy or dissipation."
                    ),
                    "normal_contact_work_bound": (
                        "Cumulative sum of absolute pointwise endpoint work; bounds the magnitude "
                        "of recorded normal work without cancellation, not the unobserved continuous path."
                    ),
                    "normal_contact_open_gap_work": (
                        "Signed endpoint contact work against change of positive gap; exposes "
                        "opening/closure quadrature defects even with exact endpoint complementarity."
                    ),
                }
                values = {key: [getattr(frame, key) for frame in self.energy_history]
                          for key in normal_channels}
                values["normal_contact_corrected_energy_residual"] = [
                    frame.mechanical_energy_residual + frame.normal_contact_work
                    for frame in self.energy_history
                ]
                result.add_histories(
                    energy_factors, values, abscissa_name="load_factor", abscissa_unit="1",
                    descriptions={**normal_channels, "normal_contact_corrected_energy_residual": (
                        "External work plus signed numerical normal-contact work minus recorded "
                        "internal energy. Retains bulk/path discretization error; not an enforced identity."
                    )},
                )
                corrected = last_energy.mechanical_energy_residual + last_energy.normal_contact_work
                result.add_quantities({
                    **{key: getattr(last_energy, key) for key in normal_channels},
                    "normal_contact_corrected_energy_residual": corrected,
                    "relative_normal_contact_corrected_energy_residual": abs(corrected) / scale,
                    "relative_normal_contact_work_bound": last_energy.normal_contact_work_bound / scale,
                }, kind="verification")
        result.metadata["mechanical_energy_ledger"] = {
            "status": (
                "complete_accepted_path"
                if self.energy_history_complete
                else "unavailable_legacy_checkpoint_without_work_history"
            ),
            "internal_energy": (
                "stored_energy + plastic_dissipation + contact_potential + "
                "friction_dissipation + friction_separation_release"
                if has_friction else (
                    "stored_energy + plastic_dissipation + contact_potential"
                    if self.contact_provider is not None
                    else "stored_energy + plastic_dissipation"
                )
            ),
            "external_work": (
                "natural_load_work + prescribed_motion_work + tool_work"
                if self.contact_provider is not None
                and self.contact_provider.has_prescribed_motion
                else "natural_load_work + prescribed_motion_work"
            ),
            "integration": "accepted_increment_trapezoidal_path",
            "friction_separation_release": (
                "reported_numerical_loss_not_coulomb_dissipation"
                if has_friction else "not_present"
            ),
            "follower_loads": (
                "consistent_external_tangent_and_current_configuration_path_work"
                if self.follower_loads
                else "not_present"
            ),
        }
        if not all(getattr(item, "physical_contact_potential_available", True)
                   for item in self._contact_providers()):
            result.metadata["mechanical_energy_ledger"].update(
                status=("complete_accepted_path_with_normal_contact_work"
                        if has_normal_work and self.energy_history_complete else
                        "unavailable_legacy_checkpoint_without_work_history" if has_normal_work else
                        "unavailable_contact_enforcement_work_not_recorded"),
                internal_energy="stored_energy + plastic_dissipation" if has_normal_work else None,
                algorithmic_functional_is_physical_energy=False,
                normal_contact_work=("signed_numerical_relative_gap_work" if has_normal_work else None),
                balance="external_work + normal_contact_work - internal_energy" if has_normal_work else None,
                bound_scope="discrete_endpoint_work_only_not_continuous_path_error" if has_normal_work else None,
                requires_increment_refinement=True,
                automatic_energy_verification=False,
            )
        for checkpoint in self.checkpoints:
            result.add_checkpoint(checkpoint)
        add_execution_trace(result, self.execution_events)
        return complete_result(
            self,
            result,
            output=output,
            # The result writer needs the nodal primary field before the
            # recovered DG0 auxiliaries. Without it the first cell field is
            # mistaken for the visualization topology.
            fields=(self.solution, *transaction_fields, reaction, *tuple(fields)),
            strict_output=strict_output,
            metadata=metadata,
        )

    def summary(self) -> dict[str, object]:
        return {
            "kind": "finite_strain_j2_standard_problem",
            "name": self.name,
            "maturity": (
                "experimental_bounded_rigid_contact_serial"
                if self.contact_provider is not None
                else "experimental_global_mpi_restart"
            ),
            "evidence_level": (
                "internal_serial_contact_restart_verified"
                if self.contact_provider is not None
                else "internal_serial_mpi_restart_verified"
            ),
            "accepted_load_factor": self.accepted_load_factor,
            "material": self.material.summary(),
            "response": self.response.summary(),
            "incrementation": self.incrementation.summary(),
            "solver": self.solver_options.summary(),
            "linear_preconditioner_near_nullspace": (
                "reference_rigid_body_3d"
                if self._rigid_near_nullspace is not None else None
            ),
            "accepted_increments": tuple(
                item.as_dict() for item in self.accepted_increments
            ),
            "attempted_increments": tuple(
                item.as_dict() for item in self.attempted_increments
            ),
            "output_every": self.output_every,
            "output_factors": self.output_factors,
            "required_load_factors": self.required_load_factors,
            "snapshot_count": len(self.snapshots),
            "checkpoint_policy": (
                None
                if self.checkpoint_policy is None
                else self.checkpoint_policy.summary()
            ),
            "checkpoint_count": len(self.checkpoints),
            "energy_frame_count": len(self.energy_history),
            "energy_history_complete": bool(self.energy_history_complete),
            "checkpoint_capabilities": self.checkpoint_capabilities().summary(
                policy=self.checkpoint_policy
            ),
            "procedure": (None if self.procedure is None else self.procedure.summary()),
            "quadrature_degree": self.quadrature_degree,
            "constraints": self.constraint_identity,
            "external_load": self.load_identity,
            "follower_loads": bool(self.follower_loads),
            "contact": (
                None
                if self.contact_provider is None
                else self.contact_provider.summary()
            ),
            "last_solve": (
                None if self.last_solve_info is None else self.last_solve_info.as_dict()
            ),
        }


FiniteStrainJ2AffineTransaction = FiniteStrainJ2StateTransaction
ExperimentalFiniteStrainPlasticityStep = FiniteStrainJ2StandardProblem


def _finite_strain_j2_transaction(
    displacement,
    material: FiniteStrainJ2Logarithmic | QuadratureMaterialMap,
    *,
    quadrature_degree: int,
    solution=None,
    accepted_solution=None,
    displacement_expression=None,
    accepted_displacement_expression=None,
    pressure_expression=None,
    plane_strain: bool = False,
) -> FiniteStrainJ2StateTransaction:
    """Create the constraint-neutral material state used by both lowerings."""

    if not isinstance(
        material,
        (FiniteStrainJ2Logarithmic, QuadratureMaterialMap),
    ):
        raise TypeError(
            "Finite-strain J2 requires FiniteStrainJ2Logarithmic or a "
            "QuadratureMaterialMap of that family."
        )
    solution = displacement.value if solution is None else solution
    domain = solution.function_space.mesh
    # Only the displacement-form hexahedron uses this Q2 integration guard.
    # A mixed displacement-pressure space has no single Basix element; its
    # supported interpolation/cell pair is validated by the mixed builder.
    if pressure_expression is None and str(domain.topology.cell_name()) == "hexahedron":
        element = solution.function_space.element.basix_element
        if int(element.degree) == 2 and int(quadrature_degree) < 4:
            raise ValueError(
                "AFM-J2-QUADRATURE: CG2 hexahedral finite-strain J2 requires "
                "bulk quadrature degree >= 4; lower-order integration can leave "
                "uncontrolled modes."
            )
    dimension = int(domain.geometry.dim)
    topology_dimension = int(domain.topology.dim)
    if topology_dimension != dimension or (
        dimension != 3 and not (dimension == 2 and plane_strain)
    ):
        raise NotImplementedError(
            "Finite-strain J2 currently requires a 3D volume mesh or the "
            "explicit 2D plane-strain mixed formulation."
        )
    if isinstance(material, QuadratureMaterialMap):
        if material.domain is not domain:
            raise ValueError(
                "Finite-strain J2 quadrature material map belongs to another mesh."
            )
        if not all(
            isinstance(item, FiniteStrainJ2Logarithmic)
            for item in material.materials.values()
        ):
            raise TypeError(
                "One finite-strain J2 Step cannot mix constitutive families."
            )
        state_schema = material.require_common_state_schema()
        material.require_common_tangent_convention()
        stored_energy_component_names = (
            material.require_common_stored_energy_component_names()
        )
    else:
        state_schema = material.state_schema
        stored_energy_component_names = material.stored_energy_component_names
    response = MaterialQuadratureResponse.create(
        domain,
        state_schema,
        degree=quadrature_degree,
        stored_energy_component_names=stored_energy_component_names,
    )
    accepted_solution = (
        fem.Function(solution.function_space, name="U_ACCEPTED")
        if accepted_solution is None
        else accepted_solution
    )
    current_displacement = (
        displacement.value
        if displacement_expression is None
        else displacement_expression
    )
    accepted_displacement = (
        accepted_solution
        if accepted_displacement_expression is None
        else accepted_displacement_expression
    )
    old_gradient = response.state.compile_expression(
        _embedded_deformation_gradient(
            accepted_displacement,
            dimension=dimension,
        ),
        value_shape=(3, 3),
    )
    new_gradient = response.state.compile_expression(
        _embedded_deformation_gradient(
            current_displacement,
            dimension=dimension,
        ),
        value_shape=(3, 3),
    )
    gradient_field = QuadratureField.create(
        domain,
        name="F",
        value_shape=(3, 3),
        degree=quadrature_degree,
    )
    gradient_field.assign(
        np.broadcast_to(np.eye(3), (len(gradient_field.values), 3, 3))
    )
    equivalent_stress = QuadratureField.create(
        domain,
        name="MISES",
        degree=quadrature_degree,
    )
    pressure_evaluator = None
    mixed_pressure = None
    inverse_bulk_modulus = None
    logarithmic_volume = None
    mixed_potential_density = None
    if pressure_expression is not None:
        if "ELENER" not in response.stored_energy_density_components:
            raise ValueError("Mixed finite-strain J2 requires the ELENER component.")
        pressure_evaluator = response.state.compile_expression(
            pressure_expression,
            value_shape=(),
        )
        common = {"degree": quadrature_degree}
        mixed_pressure = QuadratureField.create(
            domain,
            name="PRESSURE_QP",
            **common,
        )
        inverse_bulk_modulus = QuadratureField.create(
            domain,
            name="INV_BULK_MODULUS",
            **common,
        )
        logarithmic_volume = QuadratureField.create(
            domain,
            name="LOGJ",
            **common,
        )
        mixed_potential_density = QuadratureField.create(
            domain,
            name="MIXED_POTENTIAL",
            **common,
        )
        points_per_cell = len(inverse_bulk_modulus.points)
        inverse_bulk_modulus.assign(
            np.asarray(
                [
                    1.0
                    / float(
                        (
                            material.material_for_point(
                                index,
                                points_per_cell=points_per_cell,
                            )
                            if isinstance(material, QuadratureMaterialMap)
                            else material
                        ).bulk_modulus
                    )
                    for index in range(len(inverse_bulk_modulus.values))
                ],
                dtype=float,
            )
        )
    return FiniteStrainJ2StateTransaction(
        solution=solution,
        accepted_solution=accepted_solution,
        material=material,
        response=response,
        deformation_gradient_old=old_gradient,
        deformation_gradient_new=new_gradient,
        deformation_gradient=gradient_field,
        equivalent_stress=equivalent_stress,
        pressure_evaluator=pressure_evaluator,
        mixed_pressure=mixed_pressure,
        inverse_bulk_modulus=inverse_bulk_modulus,
        logarithmic_volume=logarithmic_volume,
        mixed_potential_density=mixed_potential_density,
    )


def _tabular_amplitude_load_knots(asset: amplitudes.Amplitude) -> tuple[float, ...]:
    """Return interior normalized table knots that a stateful Step must accept.

    A tabular amplitude is piecewise affine in the normalized load coordinate.
    Skipping a knot changes its prescribed path, even if Newton converges at
    the endpoint. Smooth/custom amplitudes make no breakpoint declaration.
    """

    if asset.kind != "tabular":
        return ()
    raw = np.asarray(asset.summary()["metadata"].get("times"), dtype=float)
    if raw.ndim != 1 or not len(raw) or not np.all(np.isfinite(raw)) or (
        len(raw) > 1 and not np.all(np.diff(raw) > 0.0)
    ):
        raise ValueError("Tabular load amplitude has invalid knot metadata.")
    return tuple(float(value) for value in raw if 0.0 < value < 1.0)


def finite_strain_j2_standard_problem(
    *,
    displacement,
    material: FiniteStrainJ2Logarithmic | QuadratureMaterialMap,
    external_force=None,
    follower_loads: bool = False,
    load_identity=None,
    constraints=(),
    contact=None,
    incrementation=None,
    solver_options=None,
    quadrature_degree: int = 2,
    contact_quadrature_degree: int | None = None,
    contact_integration: str | Mapping[str, str] = "gauss",
    normal_augmentation=None,
    amplitude=None,
    output_every: int | None = 1,
    output_factors=(),
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    name: str = "finite_strain_j2",
) -> FiniteStrainJ2StandardProblem:
    """Build stateful finite-strain J2 under ordinary strong boundaries."""

    selected_incrementation = step_controls.normalize(
        incrementation,
        inelastic_feedback=(
            displacement.value.function_space.mesh.comm.size == 1
            and isinstance(material, FiniteStrainJ2Logarithmic)
        ),
    )
    transaction = _finite_strain_j2_transaction(
        displacement,
        material,
        quadrature_degree=quadrature_degree,
    )
    solution = transaction.solution
    domain = solution.function_space.mesh
    response = transaction.response
    gradient_test = ufl.grad(displacement.test)
    gradient_trial = ufl.grad(displacement.trial)
    first_piola = response.first_piola_stress.function
    tangent = response.tangent.function
    i, j, k, l = ufl.indices(4)
    tangent_action = ufl.as_tensor(tangent[i, j, k, l] * gradient_trial[k, l], (i, j))
    load_factor = fem.Constant(domain, PETSc.ScalarType(0.0))
    residual = ufl.inner(first_piola, gradient_test) * response.measure
    jacobian = ufl.inner(tangent_action, gradient_test) * response.measure
    if external_force is not None:
        external_residual = load_factor * external_force.expression
        residual -= external_residual
        jacobian -= ufl.derivative(
            external_residual,
            solution,
            displacement.trial,
        )

    contact_energy_form = None
    contact_provider = contact
    if contact_quadrature_degree is not None and contact is None:
        raise ValueError("contact_quadrature_degree requires rigid contact.")
    if not (isinstance(contact_integration, str) and contact_integration == "gauss") and contact is None:
        raise ValueError("contact_integration requires rigid contact.")
    if contact is not None:
        from ..boundary_models import RigidContactPair, RigidObstaclePenaltyContact

        contact_items = tuple(contact) if isinstance(contact, (tuple, list)) else (contact,)
        if not contact_items or any(
            not isinstance(item, (RigidObstaclePenaltyContact, RigidContactPair))
            for item in contact_items
        ) or (len(contact_items) > 1 and not all(
            isinstance(item, RigidContactPair) for item in contact_items
        )):
            raise TypeError(
                "Finite-strain J2 standard contact requires one reviewed "
                "legacy plane or one or more rigid contact pairs."
            )
        from ..boundary_models.implicit_admission import fixed_plane_mpi_supported
        if domain.comm.size != 1 and not fixed_plane_mpi_supported(
            contact_items, solution.function_space, integration=contact_integration,
        ):
            raise NotImplementedError(
                "AFM-J2-CONTACT-MPI: distributed rigid contact requires one "
                "fixed frictionless analytical plane, scalar penalty, "
                "CG1 tetrahedra and Gauss integration."
            )
        if len(contact_items) == 1 and isinstance(contact_items[0], RigidObstaclePenaltyContact):
            if contact_quadrature_degree is not None:
                raise NotImplementedError(
                    "Explicit contact quadrature degree requires RigidContactPair."
                )
            if not (isinstance(contact_integration, str) and contact_integration == "gauss"):
                raise NotImplementedError(
                    "Trial active contact partition requires RigidContactPair."
                )
            plane_contact = contact_items[0]
            if plane_contact.location.domain is not domain:
                raise ValueError("Contact boundary and J2 displacement must share a mesh.")
            residual += plane_contact.form(solution, displacement.test)
            jacobian += plane_contact.tangent(
                solution,
                displacement.trial,
                displacement.test,
            )
            contact_energy_form = fem.form(plane_contact.energy_form(solution))
        else:
            from ..boundary_models.dolfinx_implicit_facet_contact import (
                dolfinx_implicit_rigid_contact,
                dolfinx_implicit_rigid_contacts,
            )
            from ..boundary_models.contact_integration_modes import (
                resolve_contact_integration_modes,
            )

            contact_modes = resolve_contact_integration_modes(
                contact_items, contact_integration,
            )

            contact_provider = (
                dolfinx_implicit_rigid_contact(
                    contact_items[0], solution,
                    contact_quadrature_degree=contact_quadrature_degree,
                    contact_integration=contact_modes[0],
                )
                if len(contact_items) == 1 else
                dolfinx_implicit_rigid_contacts(
                    contact_items, solution,
                    contact_quadrature_degree=contact_quadrature_degree,
                    contact_integration=contact_integration,
                )
            )

    if normal_augmentation is not None:
        from ..boundary_models._augmented_plane_trial_provider import (
            DolfinxAugmentedPlaneTrialProvider,
        )

        if contact_quadrature_degree is not None:
            raise NotImplementedError("AFM-CONTACT-AL-SCOPE: AL owns a fixed coalesced nodal trace.")
        contact_provider = DolfinxAugmentedPlaneTrialProvider(
            contact_provider, policy=normal_augmentation,
        )

    from .. import constraints as constraint_api

    concrete_constraints = constraint_api.constraint_assets(constraints)
    selected_bcs = []
    for item in concrete_constraints:
        if isinstance(item, constraint_api.TimeDependentDirichlet):
            raise NotImplementedError(
                "Finite-strain J2 uses one normalized Step amplitude. Declare "
                "the end-of-step strong value instead of an independent "
                "TimeDependentDirichlet history."
            )
        if hasattr(item, "bc"):
            selected_bcs.append(item.bc)
        elif callable(getattr(item, "dof_indices", None)):
            selected_bcs.append(item)
        else:
            raise TypeError(
                "finite_strain_j2_standard_problem accepts ordinary strong "
                "DirichletConstraint/RemoteDisplacementConstraint assets or "
                "raw DOLFINx DirichletBC objects; received "
                f"{type(item).__name__}."
            )
    if not selected_bcs:
        raise ValueError(
            "Finite-strain J2 standard equilibrium requires at least one "
            "strong boundary constraint."
        )
    contact_constrained_dofs = ()
    if contact is not None and all(
        isinstance(item, RigidContactPair) for item in contact_items
    ):
        contact_dofs = np.unique(np.concatenate([
            (3 * trace.node_ids[trace.shape_values != 0.0][:, None]
             + np.arange(3)).reshape(-1)
            for trace in (
                item.adapter.trace for item in contact_provider.providers
            )
        ]))
        constrained_dofs = np.unique(np.concatenate(
            [np.asarray(bc.dof_indices()[0], dtype=np.int64) for bc in selected_bcs]
        ))
        contact_constrained_dofs = tuple(
            np.intersect1d(contact_dofs, constrained_dofs).tolist()
        )
    if normal_augmentation is not None:
        from ..boundary_models._augmented_plane_trial_provider import validate_free_plane_normal_rows

        validate_free_plane_normal_rows(
            contact_provider.adapter.trace, contact_provider.surface.normal,
            contact_constrained_dofs,
        )
    value_path = constraint_api.prescribed_value_path(concrete_constraints)
    selected_amplitude = (
        amplitudes.ramp()
        if amplitude is None
        else amplitudes.as_amplitude(amplitude, name="finite_strain_j2_amplitude")
    )
    if not np.isclose(selected_amplitude(0.0), 0.0):
        raise ValueError("Finite-strain J2 amplitude must start at zero.")
    selected_options = newton() if solver_options is None else solver_options
    selected_options.linear_solver._require_unmanaged_preconditioner()
    if not bool(getattr(selected_options, "error_if_not_converged", True)):
        raise ValueError(
            "Public stateful finite-strain J2 requires error_if_not_converged=True."
        )
    if any(
        isinstance(item, RigidContactPair) and item.friction is not None
        for item in (() if contact is None else contact_items)
    ):
        linear = selected_options.linear_solver
        if linear.ksp_type.lower() in {"cg", "cr", "minres", "symmlq"} or (
            linear.pc_type.lower() in {"cholesky", "icc"}
        ):
            raise ValueError(
                "AFM-IMPLICIT-FRICTION-LINEAR: sliding Coulomb contact has "
                "a generally nonsymmetric tangent; select a nonsymmetric "
                "KSP/preconditioner policy such as direct LU or GMRES."
            )
    from .. import procedures

    selected_output_factors = tuple(float(value) for value in output_factors)
    required_load_factors = _tabular_amplitude_load_knots(selected_amplitude)
    if isinstance(selected_incrementation, step_controls.FixedIncrementation):
        missing = tuple(
            value
            for value in selected_output_factors
            if not any(
                abs(value - declared) <= 1.0e-12
                for declared in selected_incrementation.load_factors
            )
        )
        if missing:
            raise ValueError(
                "Fixed finite-strain J2 incrementation must include every "
                f"requested output factor; missing {missing}."
            )
        missing_knots = tuple(
            value
            for value in required_load_factors
            if not any(
                abs(value - declared) <= 1.0e-12
                for declared in selected_incrementation.load_factors
            )
        )
        if missing_knots:
            raise ValueError(
                "Fixed finite-strain J2 incrementation must include every "
                f"tabular amplitude knot; missing {missing_knots}."
            )

    return FiniteStrainJ2StandardProblem(
        name=name,
        solution=solution,
        accepted_solution=transaction.accepted_solution,
        material=material,
        response=response,
        residual_form=fem.form(residual),
        tangent_form=fem.form(jacobian),
        deformation_gradient_old=transaction.deformation_gradient_old,
        deformation_gradient_new=transaction.deformation_gradient_new,
        load_factor=load_factor,
        amplitude=selected_amplitude,
        bcs=tuple(selected_bcs),
        value_path=value_path,
        incrementation=selected_incrementation,
        solver_options=selected_options,
        state_transaction=transaction,
        external_force=external_force,
        follower_loads=bool(follower_loads),
        contact_provider=contact_provider,
        contact_energy_form=contact_energy_form,
        contact_constrained_dofs=contact_constrained_dofs,
        strong_constraint_assets=tuple(concrete_constraints),
        output_every=None if output_every is None else int(output_every),
        output_factors=selected_output_factors,
        required_load_factors=required_load_factors,
        progress=progress,
        status_file=status_file,
        checkpoint_policy=checkpoint_policy,
        procedure=procedures.nonlinear_static(stateful=True),
        quadrature_degree=int(quadrature_degree),
        constraint_identity=tuple(
            item.summary()
            if hasattr(item, "summary")
            else {"kind": type(item).__name__}
            for item in concrete_constraints
        ),
        load_identity=(
            load_identity
            if load_identity is not None
            else (
                None
                if external_force is None
                else (
                    external_force.summary()
                    if hasattr(external_force, "summary")
                    else {"kind": type(external_force).__name__}
                )
            )
        ),
    )


def experimental_finite_strain_j2_step(
    *,
    displacement,
    material: FiniteStrainJ2Logarithmic,
    external_force=None,
    constraints=(),
    incrementation=None,
    solver_options=None,
    quadrature_degree: int = 2,
    amplitude=None,
    name: str = "finite_strain_j2_experimental",
) -> ExperimentalFiniteStrainPlasticityStep:
    """Compatibility alias for :func:`finite_strain_j2_standard_problem`."""

    return finite_strain_j2_standard_problem(
        displacement=displacement,
        material=material,
        external_force=external_force,
        constraints=constraints,
        incrementation=incrementation,
        solver_options=solver_options,
        quadrature_degree=quadrature_degree,
        amplitude=amplitude,
        progress=False,
        name=name,
    )


def finite_strain_j2_affine_problem(
    *,
    displacement,
    material: FiniteStrainJ2Logarithmic | QuadratureMaterialMap,
    constraint,
    contact=None,
    contact_quadrature_degree: int | None = None,
    contact_integration: str | Mapping[str, str] = "gauss",
    normal_augmentation=None,
    external_force=None,
    incrementation=None,
    solver_options=None,
    quadrature_degree: int = 2,
    output_every: int | None = 1,
    output_factors=(),
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    name: str = "finite_strain_j2",
):
    """Build stateful finite-strain J2 under exact affine/MPC kinematics.

    This is an expert lowering API retained for extension and compatibility.
    Application models should use the stable ``model.step(...)`` language,
    whose provider owns validation, result lifecycle and future evolution.
    """

    from .. import problems

    control = step_controls.normalize(
        incrementation,
        inelastic_feedback=(
            displacement.value.function_space.mesh.comm.size == 1
            and isinstance(material, FiniteStrainJ2Logarithmic)
        ),
    )
    if external_force is not None:
        raise NotImplementedError(
            "The first stateful affine J2 route accepts prescribed macroscopic "
            "deformation only; affine cells with natural loads require a "
            "separate work-conjugate load contract."
        )
    if getattr(constraint, "target", None) is not displacement:
        raise ValueError("Affine finite-strain J2 constraint must target displacement.")
    if normal_augmentation is not None and contact_quadrature_degree is not None:
        raise ValueError("AFM-CONTACT-AL-SCOPE: nodal augmentation has no Gauss quadrature override.")
    contact_items = (
        () if contact is None else
        tuple(contact) if isinstance(contact, (tuple, list)) else (contact,)
    )
    contact_providers = ()
    if contact_items:
        from ..boundary_models import RigidContactPair
        from ..boundary_models.implicit_admission import (
            affine_rigid_contact_assets_supported,
        )
        from ..boundary_models.dolfinx_implicit_facet_contact import (
            dolfinx_implicit_rigid_contact,
        )
        from ..boundary_models.contact_integration_modes import (
            resolve_contact_integration_modes,
        )

        if not all(isinstance(item, RigidContactPair) for item in contact_items):
            raise NotImplementedError(
                "AFM-J2-CONTACT-MPC: affine contact accepts named "
                "RigidContactPair assets only."
            )
        if len({item.name for item in contact_items}) != len(contact_items):
            raise ValueError("Affine rigid contact pair names must be unique.")
        if not affine_rigid_contact_assets_supported(contact_items):
            raise NotImplementedError(
                "AFM-J2-CONTACT-MPC: affine contact requires serial, "
                "rigid pairs with supported geometry and "
                "normalized prescribed motion."
            )
        contact_modes = resolve_contact_integration_modes(
            contact_items, contact_integration,
        )
        if any(
            mode == "certified_closed_two_feature_research"
            and item.friction is not None
            for item, mode in zip(contact_items, contact_modes, strict=True)
        ):
            raise NotImplementedError(
                "AFM-CONTACT-RESEARCH: affine/MPC certified faces have no "
                "tangential friction law."
            )
        contact_providers = tuple(
            dolfinx_implicit_rigid_contact(
                item, displacement.value,
                contact_quadrature_degree=contact_quadrature_degree,
                contact_integration=mode,
            )
            for item, mode in zip(contact_items, contact_modes, strict=True)
        )
    elif contact_integration != "gauss":
        raise ValueError("contact_integration requires a rigid contact pair.")
    if contact_quadrature_degree is not None and not contact_items:
        raise ValueError("contact_quadrature_degree requires a rigid contact pair.")
    if normal_augmentation is not None:
        from ..boundary_models._augmented_plane_trial_provider import (
            DolfinxAugmentedPlaneTrialProvider, validate_affine_plane_normal_rows,
        )
        if len(contact_providers) != 1:
            raise NotImplementedError("AFM-CONTACT-AL-SCOPE: affine augmentation needs exactly one plane.")
        augmented = DolfinxAugmentedPlaneTrialProvider(
            contact_providers[0], policy=normal_augmentation,
        )
        validate_affine_plane_normal_rows(
            augmented.adapter.trace, augmented.surface.normal, constraint.reduction(0.),
        )
        contact_providers = (augmented,)
    transaction = _finite_strain_j2_transaction(
        displacement,
        material,
        quadrature_degree=quadrature_degree,
    )
    solution = transaction.solution
    response = transaction.response
    gradient_test = ufl.grad(displacement.test)
    gradient_trial = ufl.grad(displacement.trial)
    first_piola = response.first_piola_stress.function
    tangent = response.tangent.function
    i, j, k, l = ufl.indices(4)
    tangent_action = ufl.as_tensor(
        tangent[i, j, k, l] * gradient_trial[k, l],
        (i, j),
    )
    residual = ufl.inner(first_piola, gradient_test) * response.measure
    jacobian = ufl.inner(tangent_action, gradient_test) * response.measure

    def acceptance():
        limit = getattr(
            control,
            "maximum_inelastic_increment",
            None,
        )
        accepted = limit is None or transaction.last_maximum_plastic_increment <= float(
            limit
        )
        return {
            "accepted": accepted,
            "plastic_points": transaction.last_plastic_points,
            "maximum_plastic_increment": (transaction.last_maximum_plastic_increment),
            "message": (
                ""
                if accepted
                else (
                    "maximum equivalent plastic-strain increment "
                    f"{transaction.last_maximum_plastic_increment:.6g} exceeds "
                    f"{float(limit):.6g}"
                )
            ),
        }

    selected_solver_options = newton() if solver_options is None else solver_options
    if not bool(getattr(selected_solver_options, "error_if_not_converged", True)):
        raise ValueError(
            "Public stateful finite-strain J2 requires "
            "error_if_not_converged=True so an incomplete material path cannot "
            "be returned as a completed SimulationResult."
        )
    if any(item.friction is not None for item in contact_items):
        linear = getattr(selected_solver_options, "linear_solver", None)
        if linear is None:
            linear = selected_solver_options.linear_options
        if linear.ksp_type.lower() in {"cg", "cr", "minres", "symmlq"} or (
            linear.pc_type.lower() in {"cholesky", "icc"}
        ):
            raise ValueError(
                "AFM-IMPLICIT-FRICTION-LINEAR: affine Coulomb contact has a "
                "generally nonsymmetric reduced tangent; select LU or GMRES."
            )
    problem = problems.affine_nonlinear(
        residual,
        solution,
        jacobian=jacobian,
        constraint=constraint,
        incrementation=control,
        solver_options=selected_solver_options,
        output_every=output_every,
        output_factors=output_factors,
        state_transaction=transaction,
        full_space_operators=contact_providers,
        checkpoint_policy=checkpoint_policy,
        acceptance_check=acceptance,
        inelastic_increment_measure="maximum_plastic_increment",
        progress=progress,
        status_file=status_file,
        name=name,
    )
    if normal_augmentation is not None:
        from ._affine_normal_augmentation import AffinePlaneNormalAugmentation
        from ..boundary_models._normal_work_path import AcceptedNormalContactWork
        problem._equilibrium_procedure = AffinePlaneNormalAugmentation(contact_providers[0])
        work = AcceptedNormalContactWork(contact_providers[0])
        problem.accepted_observers = (*problem.accepted_observers, work)
        problem.accepted_history_recorders[f"normal_contact_work:{contact_providers[0].name}"] = work

    # Keep reviewed faceted-feature observations on the same accepted-boundary
    # transaction as material, tool State and MPC work. Older checkpoints may
    # resume with explicitly incomplete historical evidence; they must never
    # acquire a fabricated clean path.
    from ..boundary_models.closed_polyhedron import ClosedTriangulatedRigidSolid
    from ..boundary_models.contact_feature_path import AcceptedContactFeaturePath
    from ..boundary_models.convex_polyhedron import ConvexPolyhedralRigidSurface
    from ..boundary_models.rigid import TriangulatedRigidSurface

    polyhedral_providers = tuple(
        provider for provider in contact_providers
        if not hasattr(provider, "current_face_diagnostics") and (
            isinstance(
                provider.surface,
                (ClosedTriangulatedRigidSolid, ConvexPolyhedralRigidSurface),
            ) or (
                isinstance(provider.surface, TriangulatedRigidSurface)
                and provider.contact_integration == "reviewed_planar_branch_partition"
            )
        )
    )
    if polyhedral_providers:
        feature_path = AcceptedContactFeaturePath(polyhedral_providers)
        problem.accepted_observers = (*problem.accepted_observers, feature_path)
        problem.accepted_history_recorders["contact_features"] = feature_path

    face_providers = tuple(
        provider for provider in contact_providers
        if hasattr(provider, "current_face_diagnostics")
    )
    if face_providers:
        from ..boundary_models.contact_face_path import AcceptedContactFacePath

        face_path = AcceptedContactFacePath(face_providers)
        problem.accepted_observers = (*problem.accepted_observers, face_path)
        problem.accepted_history_recorders["contact_faces"] = face_path

    def snapshot_fields():
        return solution, transaction.snapshot_fields()

    problem.snapshot_field_factory = snapshot_fields
    problem.material = material
    problem.response = response
    problem.contact_provider = (
        contact_providers[0] if len(contact_providers) == 1 else None
    )
    problem.contact_providers = contact_providers
    problem.accepted_solution = transaction.accepted_solution
    problem.homogenized_tangent_contract = {
        "macro_kinematics": "u_equals_Tq_plus_B_Fbar",
        "macro_parameter_dependence": "kinematic_lift_only",
        "linearization": "last_accepted_increment_algorithmic_state",
    }
    from ._affine_energy import attach_affine_material_energy

    attach_affine_material_energy(problem, response, contact_providers)
    return problem


def finite_strain_j2_mixed_affine_problem(
    *,
    target,
    material: FiniteStrainJ2Logarithmic | QuadratureMaterialMap,
    constraint,
    incrementation=None,
    solver_options=None,
    quadrature_degree: int = 2,
    output_every: int | None = 1,
    output_factors=(),
    progress=True,
    status_file=None,
    checkpoint_policy=None,
    name: str = "finite_strain_j2_mixed",
):
    """Build mixed logarithmic-J2 equilibrium under affine kinematics.

    The material transaction retains the multiplicative, isochoric J2 return.
    The global formulation replaces its volumetric response by a solved mean
    Kirchhoff pressure and the perturbed constraint ``ln(J) - p/kappa = 0``.
    This is a real mixed Newton system: ``Kuu``, ``Kup``, ``Kpu`` and ``Kpp``
    are assembled together while pressure dofs remain outside the affine
    displacement reduction.  The supported pairs are P2/DG0 in 3D and the
    three-pressure-mode Q2/DPC1 pair in 2D plane strain.
    """

    from .. import problems

    if getattr(target, "kind", None) != "displacement_pressure":
        raise TypeError(
            "Mixed finite-strain J2 requires fields.displacement_pressure(...)."
        )
    if getattr(constraint, "target", None) is not target:
        raise ValueError(
            "Mixed affine finite-strain J2 constraint must target the complete "
            "displacement-pressure unknown."
        )
    domain = target.value.function_space.mesh
    dimension = int(domain.geometry.dim)
    if int(domain.topology.dim) != dimension or dimension not in {2, 3}:
        raise NotImplementedError(
            "Mixed finite-strain J2 requires a 3D volume mesh or a 2D "
            "plane-strain mesh."
        )
    pressure_family = str(getattr(target, "pressure_family", "DG")).upper()
    interpolation = (
        int(getattr(target, "displacement_degree", -1)),
        pressure_family,
        int(getattr(target, "pressure_degree", -1)),
    )
    required_interpolation = (2, "DG", 0) if dimension == 3 else (2, "DPC", 1)
    if interpolation != required_interpolation:
        label = "P2/DG0" if dimension == 3 else "Q2/DPC1"
        raise ValueError(
            f"Mixed finite-strain J2 currently requires {label} in {dimension}D."
        )
    required_cell = "tetrahedron" if dimension == 3 else "quadrilateral"
    actual_cell = str(domain.topology.cell_name())
    if actual_cell != required_cell:
        raise ValueError(
            "Mixed finite-strain J2 currently has formulation evidence only "
            f"for {required_cell} cells in {dimension}D; received {actual_cell}."
        )
    conditioning = _mixed_j2_conditioning(material)

    solution = target.value
    accepted_solution = fem.Function(target.space, name="UP_ACCEPTED")
    displacement, pressure = ufl.split(solution)
    accepted_displacement, _accepted_pressure = ufl.split(accepted_solution)
    transaction = _finite_strain_j2_transaction(
        target.displacement,
        material,
        quadrature_degree=quadrature_degree,
        solution=solution,
        accepted_solution=accepted_solution,
        displacement_expression=displacement,
        accepted_displacement_expression=accepted_displacement,
        pressure_expression=pressure,
        plane_strain=dimension == 2,
    )
    response = transaction.response
    displacement_test, pressure_test = ufl.TestFunctions(target.space)
    displacement_trial, pressure_trial = ufl.TrialFunctions(target.space)
    deformation_gradient = _embedded_deformation_gradient(
        displacement,
        dimension=dimension,
    )
    inverse_transpose = ufl.inv(deformation_gradient).T
    gradient_test = _embedded_displacement_gradient(
        displacement_test,
        dimension=dimension,
    )
    gradient_trial = _embedded_displacement_gradient(
        displacement_trial,
        dimension=dimension,
    )
    first_piola = response.first_piola_stress.function
    tangent = response.tangent.function
    inverse_bulk = transaction.inverse_bulk_modulus.function
    i, j, k, l = ufl.indices(4)
    tangent_action = ufl.as_tensor(
        tangent[i, j, k, l] * gradient_trial[k, l],
        (i, j),
    )
    displacement_residual = ufl.inner(first_piola, gradient_test) * response.measure
    pressure_residual = (
        pressure_test
        * (ufl.ln(ufl.det(deformation_gradient)) - pressure * inverse_bulk)
        * response.measure
    )
    residual = displacement_residual + pressure_residual
    jacobian = (
        ufl.inner(tangent_action, gradient_test)
        + pressure_trial * ufl.inner(inverse_transpose, gradient_test)
        + pressure_test * ufl.inner(inverse_transpose, gradient_trial)
        - pressure_test * pressure_trial * inverse_bulk
    ) * response.measure
    pressure_residual_form = fem.form(pressure_residual)

    def acceptance():
        control = step_controls.normalize(incrementation)
        limit = getattr(control, "maximum_inelastic_increment", None)
        pressure_vector = fem_petsc.assemble_vector(pressure_residual_form)
        pressure_vector.ghostUpdate(
            addv=PETSc.InsertMode.ADD,
            mode=PETSc.ScatterMode.REVERSE,
        )
        try:
            pressure_block_residual_norm = float(pressure_vector.norm())
        finally:
            pressure_vector.destroy()
        accepted = limit is None or transaction.last_maximum_plastic_increment <= float(
            limit
        )
        return {
            "accepted": accepted,
            "plastic_points": transaction.last_plastic_points,
            "maximum_plastic_increment": (transaction.last_maximum_plastic_increment),
            "maximum_quadrature_pressure_projection_defect": (
                transaction.last_maximum_pressure_projection_defect
            ),
            "pressure_block_residual_norm": pressure_block_residual_norm,
            "message": (
                ""
                if accepted
                else (
                    "maximum equivalent plastic-strain increment "
                    f"{transaction.last_maximum_plastic_increment:.6g} exceeds "
                    f"{float(limit):.6g}"
                )
            ),
        }

    selected_solver_options = newton() if solver_options is None else solver_options
    if not bool(getattr(selected_solver_options, "error_if_not_converged", True)):
        raise ValueError(
            "Public stateful finite-strain J2 requires error_if_not_converged=True."
        )
    problem = problems.affine_nonlinear(
        residual,
        solution,
        jacobian=jacobian,
        constraint=constraint,
        incrementation=step_controls.normalize(incrementation),
        solver_options=selected_solver_options,
        output_every=output_every,
        output_factors=output_factors,
        state_transaction=transaction,
        checkpoint_policy=checkpoint_policy,
        acceptance_check=acceptance,
        progress=progress,
        status_file=status_file,
        name=name,
    )
    problem.primary_fields = {
        "U": target.displacement,
        "MEAN_KIRCHHOFF_STRESS": target.pressure,
    }
    problem.result_field_factory = lambda: (
        target.collapsed_displacement(name="U"),
        target.collapsed_pressure(name="MEAN_KIRCHHOFF_STRESS"),
    )

    def snapshot_fields():
        return (
            target.collapsed_displacement(name="U"),
            {
                "MEAN_KIRCHHOFF_STRESS": target.collapsed_pressure(
                    name="MEAN_KIRCHHOFF_STRESS"
                ),
                **transaction.snapshot_fields(),
            },
        )

    problem.snapshot_field_factory = snapshot_fields
    problem.material = material
    problem.response = response
    problem.accepted_solution = transaction.accepted_solution
    problem.homogenized_tangent_contract = {
        "macro_kinematics": "u_equals_Tq_plus_B_Fbar",
        "macro_parameter_dependence": "kinematic_lift_only",
        "linearization": "last_accepted_increment_algorithmic_state",
    }
    problem.mixed_formulation = {
        "unknown": (
            "P2_displacement_DG0_pressure"
            if dimension == 3
            else "Q2_displacement_DPC1_pressure"
        ),
        "kinematics": "3D" if dimension == 3 else "2D_plane_strain_F33_equals_1",
        "pressure_measure": "mean_kirchhoff_stress_positive_in_tension",
        "volumetric_constraint": "ln(J)-p/kappa=0",
        "blocks": ("Kuu", "Kup", "Kpu", "Kpp"),
        "primary_pressure_field": "MEAN_KIRCHHOFF_STRESS",
        "condensed_energy_representation": (
            "deviatoric_elastic_plus_pressure_squared_over_two_bulk; "
            "pointwise_equivalent_to_primal_storage_only_when_p_equals_bulk_logJ"
        ),
        "variational_density_field": "MIXED_POTENTIAL",
        "conditioning": conditioning,
    }
    problem.pressure_block_residual_form = pressure_residual_form
    return problem
