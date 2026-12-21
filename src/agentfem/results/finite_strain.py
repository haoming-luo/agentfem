# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Finite-strain field output and periodic-cell homogenization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import ufl
import basix.ufl
from dolfinx import fem

from ..constitutive import hyperelasticity
from .field_catalog import resolve_field_variables
from .quantities import integral


@dataclass(frozen=True)
class HomogenizedFrame:
    """Macroscopic response reconstructed from one periodic-cell state."""

    load_factor: float
    deformation_gradient: np.ndarray
    green_lagrange_strain: np.ndarray
    logarithmic_strain: np.ndarray
    first_piola_stress: np.ndarray
    cauchy_stress: np.ndarray
    deformation_jacobian: float
    strain_energy_density: float
    solid_reference_fraction: float
    solid_current_fraction: float
    stress_consistency_error: float
    elastic_energy_density: float | None = None
    hardening_energy_density: float | None = None
    plastic_dissipation_density: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "load_factor": self.load_factor,
            "deformation_gradient": self.deformation_gradient.tolist(),
            "green_lagrange_strain": self.green_lagrange_strain.tolist(),
            "logarithmic_strain": self.logarithmic_strain.tolist(),
            "first_piola_stress": self.first_piola_stress.tolist(),
            "cauchy_stress": self.cauchy_stress.tolist(),
            "deformation_jacobian": self.deformation_jacobian,
            "strain_energy_density": self.strain_energy_density,
            "solid_reference_fraction": self.solid_reference_fraction,
            "solid_current_fraction": self.solid_current_fraction,
            "stress_consistency_error": self.stress_consistency_error,
            "elastic_energy_density": self.elastic_energy_density,
            "hardening_energy_density": self.hardening_energy_density,
            "plastic_dissipation_density": self.plastic_dissipation_density,
        }

    @classmethod
    def from_dict(cls, record) -> "HomogenizedFrame":
        """Restore one lightweight macroscopic frame from checkpoint JSON."""

        return cls(
            load_factor=float(record["load_factor"]),
            deformation_gradient=np.asarray(
                record["deformation_gradient"], dtype=float
            ),
            green_lagrange_strain=np.asarray(
                record["green_lagrange_strain"], dtype=float
            ),
            logarithmic_strain=np.asarray(
                record["logarithmic_strain"], dtype=float
            ),
            first_piola_stress=np.asarray(
                record["first_piola_stress"], dtype=float
            ),
            cauchy_stress=np.asarray(record["cauchy_stress"], dtype=float),
            deformation_jacobian=float(record["deformation_jacobian"]),
            strain_energy_density=float(record["strain_energy_density"]),
            solid_reference_fraction=float(record["solid_reference_fraction"]),
            solid_current_fraction=float(record["solid_current_fraction"]),
            stress_consistency_error=float(record["stress_consistency_error"]),
            elastic_energy_density=(
                None
                if record.get("elastic_energy_density") is None
                else float(record["elastic_energy_density"])
            ),
            hardening_energy_density=(
                None
                if record.get("hardening_energy_density") is None
                else float(record["hardening_energy_density"])
            ),
            plastic_dissipation_density=(
                None
                if record.get("plastic_dissipation_density") is None
                else float(record["plastic_dissipation_density"])
            ),
        )


@dataclass(frozen=True)
class StressStateInvariants:
    """Three-dimensional Cauchy-stress invariants with explicit validity.

    Triaxiality and normalized Lode parameter are undefined for a vanishing
    deviatoric stress.  They are represented by ``None`` rather than silently
    inserting a numerical value into a scientific history.
    """

    mean_stress: float
    von_mises_stress: float
    third_deviatoric_invariant: float
    triaxiality: float | None
    normalized_lode_parameter: float | None
    deviatoric_state_defined: bool
    symmetry_error: float

    def as_dict(self) -> dict[str, object]:
        return {
            "mean_stress": self.mean_stress,
            "von_mises_stress": self.von_mises_stress,
            "third_deviatoric_invariant": self.third_deviatoric_invariant,
            "triaxiality": self.triaxiality,
            "normalized_lode_parameter": self.normalized_lode_parameter,
            "deviatoric_state_defined": self.deviatoric_state_defined,
            "symmetry_error": self.symmetry_error,
            "triaxiality_convention": "mean_cauchy_stress / von_mises_stress",
            "lode_convention": "1 - 2/pi * acos(27*J3/(2*q^3))",
        }


@dataclass(frozen=True)
class HillMandelIncrement:
    """Finite-strain macrohomogeneity evidence over one accepted increment."""

    start_load_factor: float
    load_factor: float
    microscopic_work_density: float
    macroscopic_work_density: float
    residual: float
    relative_error: float

    def as_dict(self) -> dict[str, float]:
        return {
            "start_load_factor": self.start_load_factor,
            "load_factor": self.load_factor,
            "microscopic_work_density": self.microscopic_work_density,
            "macroscopic_work_density": self.macroscopic_work_density,
            "residual": self.residual,
            "relative_error": self.relative_error,
        }

    @classmethod
    def from_dict(cls, record) -> "HillMandelIncrement":
        """Restore one accepted-increment macrohomogeneity record."""

        return cls(**{name: float(record[name]) for name in cls.__dataclass_fields__})


@dataclass(frozen=True)
class MixedJ2ElasticEnergyDiagnostics:
    r"""Volume-normalized energy identity for mixed finite-strain J2 fields.

    ``pressure`` is the mean Kirchhoff stress, positive in tension, and
    ``inverse_bulk_modulus`` is :math:`1/\kappa`.  With
    :math:`r_p=\ln J-p/\kappa`, the reported channels satisfy

    .. math::

       \overline{\psi}_{\mathrm{primal}}
       -\overline{\psi}_{\mathrm{condensed}}
       = \overline{p r_p}
       + \overline{\tfrac{1}{2}\kappa r_p^2}.

    The overbar denotes integration over owned material quadrature points
    followed by MPI reduction and division by ``reference_volume``.  The
    pressure-orthogonality channel is signed; it vanishes when the accepted
    mixed pressure equation is satisfied with ``pressure`` as a test field.
    The constraint-defect channel is nonnegative and measures the remaining
    pointwise departure from :math:`p=\kappa\ln J`.

    The energy gap and pressure-orthogonality channels are signed.  The
    pressure-constraint-defect energy is nonnegative.

    ``algebraic_identity_verified`` certifies only the algebraic identity and
    aligned finite input fields.  It is deliberately not a solver-convergence
    or benchmark-verification claim.
    """

    primal_elastic_energy_density: float
    condensed_elastic_energy_density: float
    signed_energy_gap_density: float
    pressure_orthogonality_density: float
    pressure_constraint_defect_energy_density: float
    algebraic_identity_residual_density: float
    integrated_absolute_algebraic_identity_residual_density: float
    maximum_absolute_algebraic_identity_residual: float
    maximum_absolute_pressure_constraint_residual: float
    rms_pressure_constraint_residual: float
    integrated_reference_measure: float
    reference_volume: float
    integration_point_count: int
    algebraic_identity_verified: bool

    def __post_init__(self) -> None:
        scalar_names = (
            "primal_elastic_energy_density",
            "condensed_elastic_energy_density",
            "signed_energy_gap_density",
            "pressure_orthogonality_density",
            "pressure_constraint_defect_energy_density",
            "algebraic_identity_residual_density",
            "integrated_absolute_algebraic_identity_residual_density",
            "maximum_absolute_algebraic_identity_residual",
            "maximum_absolute_pressure_constraint_residual",
            "rms_pressure_constraint_residual",
            "integrated_reference_measure",
            "reference_volume",
        )
        if any(not np.isfinite(getattr(self, name)) for name in scalar_names):
            raise ValueError("Mixed J2 energy diagnostics must be finite.")
        if self.integrated_reference_measure <= 0.0 or self.reference_volume <= 0.0:
            raise ValueError(
                "Mixed J2 energy diagnostics require positive integration "
                "measure and reference volume."
            )
        if self.integration_point_count <= 0:
            raise ValueError(
                "Mixed J2 energy diagnostics require at least one owned "
                "integration point globally."
            )
        scale = max(
            abs(self.signed_energy_gap_density),
            abs(self.pressure_orthogonality_density),
            abs(self.pressure_constraint_defect_energy_density),
            np.finfo(float).tiny,
        )
        tolerance = 512.0 * np.finfo(float).eps * scale
        if self.pressure_constraint_defect_energy_density < -tolerance:
            raise ValueError(
                "Mixed J2 pressure constraint-defect energy must be nonnegative."
            )
        if self.integrated_absolute_algebraic_identity_residual_density > tolerance:
            raise ValueError(
                "Mixed J2 primal/condensed energy decomposition is inconsistent."
            )
        if not self.algebraic_identity_verified:
            raise ValueError(
                "Mixed J2 diagnostics cannot be constructed without a verified "
                "energy decomposition."
            )

    def as_dict(self) -> dict[str, object]:
        """Return JSON-ready scientific channels and their conventions."""

        return {
            "kind": "mixed_j2_elastic_energy_diagnostics",
            "schema": "agentfem.mixed-j2-elastic-energy-diagnostics",
            "schema_version": "0.1.0",
            "primal_elastic_energy_density": self.primal_elastic_energy_density,
            "condensed_elastic_energy_density": (
                self.condensed_elastic_energy_density
            ),
            "signed_energy_gap_density": self.signed_energy_gap_density,
            "pressure_orthogonality_density": (
                self.pressure_orthogonality_density
            ),
            "pressure_constraint_defect_energy_density": (
                self.pressure_constraint_defect_energy_density
            ),
            "algebraic_identity_residual_density": (
                self.algebraic_identity_residual_density
            ),
            "integrated_absolute_algebraic_identity_residual_density": (
                self.integrated_absolute_algebraic_identity_residual_density
            ),
            "maximum_absolute_algebraic_identity_residual": (
                self.maximum_absolute_algebraic_identity_residual
            ),
            "maximum_absolute_pressure_constraint_residual": (
                self.maximum_absolute_pressure_constraint_residual
            ),
            "rms_pressure_constraint_residual": (
                self.rms_pressure_constraint_residual
            ),
            "integrated_reference_measure": self.integrated_reference_measure,
            "reference_volume": self.reference_volume,
            "integration_point_count": self.integration_point_count,
            "algebraic_identity_verified": self.algebraic_identity_verified,
            "pressure_measure": "mean_kirchhoff_stress_positive_in_tension",
            "pressure_constraint_residual": "ln(J) - p/kappa",
            "normalization": "integral_over_material_reference_measure / reference_volume",
            "energy_identity": (
                "primal - condensed = pressure_orthogonality + "
                "pressure_constraint_defect"
            ),
        }


def mixed_j2_elastic_energy_diagnostics(
    *,
    deformation_gradient,
    pressure,
    inverse_bulk_modulus,
    condensed_elastic_energy_density,
    reference_volume: float,
) -> MixedJ2ElasticEnergyDiagnostics:
    r"""Audit mixed J2 elastic energy using aligned accepted quadrature fields.

    All four inputs must be :class:`~agentfem.constitutive.QuadratureField`
    instances from one constitutive transaction, on one mesh and with exactly
    the same quadrature points and weights.  Tensor values use the common
    embedded ``3 x 3`` representation; the other fields are scalar.  Only
    owned cells contribute, so ghost cells are never double-counted under MPI.

    The condensed input is the complete recoverable elastic energy density,
    including :math:`p^2/(2\kappa)`.  This function replaces that volumetric
    term by :math:`\kappa(\ln J)^2/2` to recover the primal channel.  It does
    not reconstruct deviatoric energy from a different material law.

    Invalid aligned fields fail collectively before integration once the
    reference deformation-gradient field provides the MPI communicator.
    ``reference_volume`` may exceed the integrated material measure, as it
    does for an RVE whose normalization includes voids.
    """

    from ..constitutive.quadrature import QuadratureField

    if not isinstance(deformation_gradient, QuadratureField):
        raise TypeError("deformation_gradient must be a QuadratureField.")
    domain = deformation_gradient.function.function_space.mesh
    comm = domain.comm
    fields = (
        ("deformation_gradient", deformation_gradient, (3, 3)),
        ("pressure", pressure, ()),
        ("inverse_bulk_modulus", inverse_bulk_modulus, ()),
        (
            "condensed_elastic_energy_density",
            condensed_elastic_energy_density,
            (),
        ),
    )
    local_problem = None
    local_values = None
    try:
        selected_volume = float(reference_volume)
        if not np.isfinite(selected_volume) or selected_volume <= 0.0:
            raise ValueError("reference_volume must be finite and positive.")
        for name, selected, expected_shape in fields:
            if not isinstance(selected, QuadratureField):
                raise TypeError(f"{name} must be a QuadratureField.")
            if selected.function.function_space.mesh is not domain:
                raise ValueError(f"{name} belongs to another mesh.")
            if tuple(selected.value_shape) != expected_shape:
                raise ValueError(
                    f"{name} requires value shape {expected_shape}, got "
                    f"{tuple(selected.value_shape)}."
                )
            if not np.array_equal(
                selected.points,
                deformation_gradient.points,
            ) or not np.array_equal(
                selected.weights,
                deformation_gradient.weights,
            ):
                raise ValueError(
                    f"{name} does not share the deformation-gradient "
                    "quadrature rule."
                )
        values = tuple(
            np.asarray(selected.owned_values, dtype=float)
            for _, selected, _ in fields
        )
        F_values = values[0]
        scalar_values = tuple(value.reshape(-1) for value in values[1:])
        weights = np.asarray(
            deformation_gradient.owned_physical_weights(),
            dtype=float,
        ).reshape(-1)
        count = len(F_values)
        if F_values.shape != (count, 3, 3) or any(
            len(value) != count for value in scalar_values
        ) or len(weights) != count:
            raise ValueError(
                "Mixed J2 diagnostic fields are not point-aligned on owned cells."
            )
        if any(not np.all(np.isfinite(value)) for value in (*values, weights)):
            raise ValueError(
                "Mixed J2 diagnostic fields and physical weights must be finite."
            )
        if np.any(weights < 0.0):
            raise ValueError("Mixed J2 physical quadrature weights must be nonnegative.")
        determinants = np.linalg.det(F_values)
        if np.any(determinants <= 0.0):
            raise ValueError(
                "Mixed J2 energy diagnostics require positive deformation "
                "Jacobians at every integration point."
            )
        selected_pressure, selected_inverse_bulk, selected_condensed = scalar_values
        if np.any(selected_inverse_bulk <= 0.0):
            raise ValueError(
                "inverse_bulk_modulus must be positive at every integration point."
            )
        local_values = (
            weights,
            np.log(determinants),
            selected_pressure,
            selected_inverse_bulk,
            selected_condensed,
        )
    except Exception as exc:
        local_problem = f"{type(exc).__name__}: {exc}"
    problems = comm.allgather(local_problem)
    if any(problem is not None for problem in problems):
        rank = next(
            index for index, problem in enumerate(problems) if problem is not None
        )
        raise RuntimeError(
            f"Rank {rank}: invalid mixed J2 energy diagnostic fields: "
            f"{problems[rank]}"
        )

    volumes = tuple(float(value) for value in comm.allgather(reference_volume))
    if not np.allclose(volumes, volumes[0], rtol=0.0, atol=0.0):
        raise RuntimeError(
            "Mixed J2 energy diagnostics require the same reference_volume "
            "on every MPI rank."
        )
    selected_volume = volumes[0]
    weights, logarithmic_volume, pressure_values, inverse_bulk, condensed = (
        local_values
    )
    constraint_residual = logarithmic_volume - pressure_values * inverse_bulk
    # Factor the difference of squares.  This retains the small energy gap
    # when an almost-stationary pressure makes the two volumetric energies
    # nearly equal.
    energy_gap = 0.5 * constraint_residual * (
        logarithmic_volume / inverse_bulk + pressure_values
    )
    pressure_orthogonality = pressure_values * constraint_residual
    constraint_defect = 0.5 * constraint_residual**2 / inverse_bulk
    decomposition_residual = (
        energy_gap - pressure_orthogonality - constraint_defect
    )
    primal = condensed + energy_gap
    integrands = np.asarray(
        (
            primal,
            condensed,
            energy_gap,
            pressure_orthogonality,
            constraint_defect,
            decomposition_residual,
            np.abs(decomposition_residual),
            constraint_residual**2,
            np.ones_like(weights),
        )
    )
    local_integrals = np.einsum("ip,p->i", integrands, weights)
    global_integrals = np.asarray(comm.allreduce(local_integrals), dtype=float)
    global_point_count = int(comm.allreduce(len(weights)))
    local_maximum = float(np.max(np.abs(constraint_residual), initial=0.0))
    global_maximum = float(comm.allreduce(local_maximum, op=_mpi_max()))
    integrated_measure = float(global_integrals[8])
    if integrated_measure <= 0.0 or global_point_count <= 0:
        raise RuntimeError(
            "Mixed J2 energy diagnostics require positive global material measure."
        )
    normalized = global_integrals[:7] / selected_volume
    rms_constraint_residual = float(
        np.sqrt(max(0.0, global_integrals[7] / integrated_measure))
    )
    pointwise_identity_scale = np.maximum.reduce(
        (
            np.abs(energy_gap),
            np.abs(pressure_orthogonality),
            np.abs(constraint_defect),
            np.full_like(energy_gap, np.finfo(float).tiny),
        )
    )
    local_identity_scale = float(np.max(pointwise_identity_scale, initial=0.0))
    global_identity_scale = float(
        comm.allreduce(local_identity_scale, op=_mpi_max())
    )
    local_identity_residual = float(
        np.max(np.abs(decomposition_residual), initial=0.0)
    )
    global_identity_residual = float(
        comm.allreduce(local_identity_residual, op=_mpi_max())
    )
    verified = bool(
        global_identity_residual
        <= 512.0 * np.finfo(float).eps * global_identity_scale
    )
    return MixedJ2ElasticEnergyDiagnostics(
        primal_elastic_energy_density=float(normalized[0]),
        condensed_elastic_energy_density=float(normalized[1]),
        signed_energy_gap_density=float(normalized[2]),
        pressure_orthogonality_density=float(normalized[3]),
        pressure_constraint_defect_energy_density=float(normalized[4]),
        algebraic_identity_residual_density=float(normalized[5]),
        integrated_absolute_algebraic_identity_residual_density=float(normalized[6]),
        maximum_absolute_algebraic_identity_residual=global_identity_residual,
        maximum_absolute_pressure_constraint_residual=global_maximum,
        rms_pressure_constraint_residual=rms_constraint_residual,
        integrated_reference_measure=integrated_measure,
        reference_volume=selected_volume,
        integration_point_count=global_point_count,
        algebraic_identity_verified=verified,
    )


@dataclass(frozen=True)
class HomogenizedAlgorithmicTangent:
    """Condensed current-state tangent for a prescribed periodic cell.

    The tensor is reported as a matrix in the constraint provider's declared
    component order.  It is obtained from the converged full Jacobian and the
    exact affine kinematic lift; no load-path rerun or finite-difference
    perturbation of the scientific model is performed.
    """

    values: np.ndarray
    component_order: tuple[str, ...]
    start_load_factor: float
    load_factor: float
    reference_volume: float
    constraint_fingerprint: str
    full_dofs: int
    reduced_dofs: int
    linear_solver: dict[str, object]
    linearization_state_basis: str
    response_generation: int
    linearization_origin: tuple[float, float, float]
    linear_solve_reasons: tuple[int, ...]
    linear_solve_iterations: tuple[int, ...]
    linear_solve_residual_norms: tuple[float, ...]
    maximum_relative_equilibrium_sensitivity: float
    relative_major_symmetry_error: float

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        order = tuple(str(value) for value in self.component_order)
        origin = tuple(float(value) for value in self.linearization_origin)
        size = len(order)
        scalars = (
            self.start_load_factor,
            self.load_factor,
            self.reference_volume,
            self.maximum_relative_equilibrium_sensitivity,
            self.relative_major_symmetry_error,
            *self.linear_solve_residual_norms,
        )
        if values.shape != (size, size) or size not in {4, 9}:
            raise ValueError(
                "Homogenized algorithmic tangent requires one 4x4 or 9x9 matrix."
            )
        if not np.all(np.isfinite(values)) or any(
            not np.isfinite(value) for value in scalars
        ):
            raise ValueError("Homogenized tangent evidence must be finite.")
        if self.reference_volume <= 0.0:
            raise ValueError("Homogenized tangent reference_volume must be positive.")
        if not 0.0 <= self.start_load_factor < self.load_factor <= 1.0 + 1.0e-12:
            raise ValueError(
                "Homogenized tangent requires one positive accepted load increment."
            )
        if not str(self.constraint_fingerprint).strip():
            raise ValueError("Homogenized tangent requires a constraint fingerprint.")
        if not 0 < int(self.reduced_dofs) <= int(self.full_dofs):
            raise ValueError("Homogenized tangent DOF counts are inconsistent.")
        if self.linearization_state_basis != "pre_increment_committed_state":
            raise ValueError("Homogenized tangent linearization basis is unsupported.")
        if (
            isinstance(self.response_generation, bool)
            or int(self.response_generation) != self.response_generation
            or int(self.response_generation) <= 0
        ):
            raise ValueError(
                "Homogenized tangent response_generation must be a positive integer."
            )
        expected_origin = (
            float(self.start_load_factor),
            float(self.start_load_factor),
            float(self.load_factor),
        )
        if len(origin) != 3 or not np.allclose(
            origin,
            expected_origin,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError(
                "Homogenized tangent linearization_origin must identify the "
                "pre-increment committed, start, and target load factors."
            )
        if not (
            len(self.linear_solve_reasons)
            == len(self.linear_solve_iterations)
            == len(self.linear_solve_residual_norms)
            == size
        ):
            raise ValueError(
                "Homogenized tangent needs one linear-solve record per column."
            )
        if any(reason <= 0 for reason in self.linear_solve_reasons):
            raise ValueError("Homogenized tangent contains a failed linear solve.")
        if min(
            self.maximum_relative_equilibrium_sensitivity,
            self.relative_major_symmetry_error,
        ) < 0.0:
            raise ValueError("Homogenized tangent error measures must be nonnegative.")
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "component_order", order)
        object.__setattr__(self, "linear_solver", dict(self.linear_solver))
        object.__setattr__(self, "response_generation", int(self.response_generation))
        object.__setattr__(self, "linearization_origin", origin)

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "homogenized_algorithmic_tangent",
            "schema": "agentfem.homogenized-algorithmic-tangent",
            "schema_version": "0.1.0",
            "values": self.values.tolist(),
            "component_order": self.component_order,
            "start_load_factor": self.start_load_factor,
            "load_factor": self.load_factor,
            "reference_volume": self.reference_volume,
            "constraint_fingerprint": self.constraint_fingerprint,
            "full_dofs": self.full_dofs,
            "reduced_dofs": self.reduced_dofs,
            "linear_solver": self.linear_solver,
            "linearization_state_basis": self.linearization_state_basis,
            "response_generation": self.response_generation,
            "linearization_origin": self.linearization_origin,
            "linear_solve_reasons": self.linear_solve_reasons,
            "linear_solve_iterations": self.linear_solve_iterations,
            "linear_solve_residual_norms": self.linear_solve_residual_norms,
            "maximum_relative_equilibrium_sensitivity": (
                self.maximum_relative_equilibrium_sensitivity
            ),
            "relative_major_symmetry_error": self.relative_major_symmetry_error,
            "method": "schur_condensation_of_converged_full_jacobian",
            "state_semantics": (
                "last accepted increment algorithmic material state, verified "
                "by the state-owned linearization token; no load-path rerun"
            ),
        }


@dataclass(frozen=True)
class HomogenizedTangentFiniteDifferenceCheck:
    """Independent central-difference check of a homogenized tangent.

    Columns of ``finite_difference`` are obtained by perturbing the final
    macroscopic gradient while holding the pre-increment committed state and
    every earlier path knot fixed. This is deliberately distinct from
    differentiating a completely perturbed loading history.
    """

    analytical: np.ndarray
    finite_difference: np.ndarray
    perturbation_steps: tuple[float, ...]
    component_order: tuple[str, ...]
    column_relative_errors: tuple[float, ...]
    relative_frobenius_error: float
    relative_tolerance: float
    passed: bool

    def __post_init__(self) -> None:
        analytical = np.asarray(self.analytical, dtype=float)
        finite_difference = np.asarray(self.finite_difference, dtype=float)
        order = tuple(str(value) for value in self.component_order)
        steps = tuple(float(value) for value in self.perturbation_steps)
        errors = tuple(float(value) for value in self.column_relative_errors)
        size = len(order)
        if analytical.shape != (size, size) or finite_difference.shape != (
            size,
            size,
        ):
            raise ValueError(
                "Homogenized tangent check requires two square matrices in "
                "the declared component order."
            )
        scalars = (
            *steps,
            *errors,
            self.relative_frobenius_error,
            self.relative_tolerance,
        )
        if (
            size not in {4, 9}
            or len(steps) != size
            or len(errors) != size
            or not np.all(np.isfinite(analytical))
            or not np.all(np.isfinite(finite_difference))
            or any(not np.isfinite(value) for value in scalars)
        ):
            raise ValueError("Homogenized tangent check contains invalid evidence.")
        if min(steps) <= 0.0 or min(errors) < 0.0:
            raise ValueError("Perturbations must be positive and errors nonnegative.")
        if self.relative_frobenius_error < 0.0 or self.relative_tolerance <= 0.0:
            raise ValueError("Homogenized tangent check tolerances are invalid.")
        if bool(self.passed) != (
            self.relative_frobenius_error <= self.relative_tolerance
            and max(errors) <= self.relative_tolerance
        ):
            raise ValueError("Homogenized tangent check pass state is inconsistent.")
        object.__setattr__(self, "analytical", analytical.copy())
        object.__setattr__(self, "finite_difference", finite_difference.copy())
        object.__setattr__(self, "component_order", order)
        object.__setattr__(self, "perturbation_steps", steps)
        object.__setattr__(self, "column_relative_errors", errors)

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": "homogenized_tangent_finite_difference_check",
            "schema": "agentfem.homogenized-tangent-fd-check",
            "schema_version": "0.1.0",
            "analytical": self.analytical.tolist(),
            "finite_difference": self.finite_difference.tolist(),
            "perturbation_steps": self.perturbation_steps,
            "component_order": self.component_order,
            "column_relative_errors": self.column_relative_errors,
            "relative_frobenius_error": self.relative_frobenius_error,
            "relative_tolerance": self.relative_tolerance,
            "passed": self.passed,
            "difference_method": "centered_final_macro_gradient_perturbation",
            "state_basis": "fixed_pre_increment_committed_state",
        }


def check_homogenized_algorithmic_tangent(
    analytical,
    *,
    plus_first_piola,
    minus_first_piola,
    perturbation_steps,
    component_order,
    relative_tolerance: float = 1.0e-3,
) -> HomogenizedTangentFiniteDifferenceCheck:
    """Compare a condensed macro tangent with fixed-old-state differences.

    ``plus_first_piola`` and ``minus_first_piola`` have one response vector
    per column. They must come from paths that are identical through the
    pre-final accepted state and differ only by ``+/- perturbation_steps[j]``
    in final macroscopic component ``j``.
    """

    selected = np.asarray(analytical, dtype=float)
    plus = np.asarray(plus_first_piola, dtype=float)
    minus = np.asarray(minus_first_piola, dtype=float)
    steps = np.asarray(perturbation_steps, dtype=float)
    order = tuple(str(value) for value in component_order)
    size = len(order)
    expected_shape = (size, size)
    if any(
        value.shape != expected_shape for value in (selected, plus, minus)
    ):
        raise ValueError(
            "Analytical and perturbed first-Piola arrays must be square in "
            "the declared component order."
        )
    if steps.shape != (size,) or not np.all(np.isfinite(steps)) or np.min(steps) <= 0.0:
        raise ValueError("One finite positive perturbation is required per column.")
    if not np.all(np.isfinite(plus)) or not np.all(np.isfinite(minus)):
        raise ValueError("Perturbed first-Piola responses must be finite.")
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("relative_tolerance must be finite and positive.")
    finite_difference = (plus - minus) / (2.0 * steps[np.newaxis, :])
    difference = selected - finite_difference
    tiny = np.finfo(float).tiny
    column_errors = tuple(
        float(np.linalg.norm(difference[:, column]))
        / max(float(np.linalg.norm(finite_difference[:, column])), tiny)
        for column in range(size)
    )
    relative_error = float(np.linalg.norm(difference)) / max(
        float(np.linalg.norm(finite_difference)),
        tiny,
    )
    passed = bool(relative_error <= tolerance and max(column_errors) <= tolerance)
    return HomogenizedTangentFiniteDifferenceCheck(
        analytical=selected,
        finite_difference=finite_difference,
        perturbation_steps=tuple(float(value) for value in steps),
        component_order=order,
        column_relative_errors=column_errors,
        relative_frobenius_error=relative_error,
        relative_tolerance=tolerance,
        passed=passed,
    )


def homogenized_algorithmic_tangent(
    problem,
    constraint,
    *,
    linear_solver_options=None,
) -> HomogenizedAlgorithmicTangent:
    r"""Condense a converged periodic-cell Jacobian to :math:`d\bar P/d\bar F`.

    For ``u = T q + B Fbar``, equilibrium sensitivity gives

    .. math::

       \bar{\mathbb A}V =
       B^T K B - B^T K T (T^T K T)^{-1} T^T K B.

    ``constraint`` owns the exact affine lift ``B`` and reference volume;
    ``problem`` owns the current assembled Jacobian ``K``.  The function is a
    serial recovery route because the mixed affine reduction is currently
    serial.  Every condensed column carries PETSc convergence evidence and a
    reduced-equilibrium sensitivity residual.
    """

    import dolfinx.fem.petsc as fem_petsc
    from .. import solvers
    from ..constraints import AffineMacroGradientLift

    if getattr(problem, "constraint", None) is not constraint:
        raise ValueError(
            "Homogenized tangent requires the exact constraint consumed by "
            "the converged problem."
        )
    required_contract = {
        "macro_kinematics": "u_equals_Tq_plus_B_Fbar",
        "macro_parameter_dependence": "kinematic_lift_only",
        "linearization": "last_accepted_increment_algorithmic_state",
    }
    if getattr(problem, "homogenized_tangent_contract", None) != required_contract:
        raise NotImplementedError(
            "Homogenized tangent recovery requires a provider declaring that "
            "the macroscopic gradient enters only through the exact affine "
            "kinematic lift. Unknown explicit macro-parameter dependence "
            "would require additional residual derivatives."
        )
    solution = getattr(problem, "solution", None)
    jacobian_form = getattr(problem, "jacobian_form", None)
    if solution is None or jacobian_form is None:
        raise TypeError(
            "Homogenized tangent requires a problem exposing solution and "
            "jacobian_form."
        )
    comm = solution.function_space.mesh.comm
    if comm.size != 1:
        raise NotImplementedError(
            "Homogenized tangent condensation currently requires the verified "
            "serial affine reduction."
        )
    solve_info = getattr(problem, "last_solve_info", None)
    if solve_info is None or not bool(getattr(solve_info, "completed_step", False)):
        raise RuntimeError(
            "Homogenized tangent requires a completed converged load step."
        )
    accepted_increments = tuple(getattr(problem, "accepted_increments", ()))
    if not accepted_increments:
        raise RuntimeError(
            "Homogenized tangent requires an identified accepted increment."
        )
    last_increment = accepted_increments[-1]
    if not bool(getattr(last_increment, "converged", False)):
        raise RuntimeError("The final accepted increment is not converged.")
    start_load_factor = float(last_increment.start_load_factor)
    load_factor = float(getattr(problem, "accepted_load_factor", 1.0))
    if abs(float(last_increment.load_factor) - load_factor) > 1.0e-12:
        raise RuntimeError(
            "Accepted increment history and problem load factor disagree."
        )
    transaction = getattr(problem, "state_transaction", None)
    linearization_provider = getattr(
        transaction,
        "algorithmic_linearization_evidence",
        None,
    )
    if not callable(linearization_provider):
        raise TypeError(
            "Homogenized tangent recovery requires state-owned algorithmic "
            "linearization evidence."
        )
    linearization_evidence = linearization_provider(
        start_factor=start_load_factor,
        target_factor=load_factor,
    )
    accepted_solution = getattr(problem, "accepted_solution", None)
    if accepted_solution is None or not np.allclose(
        solution.x.array,
        accepted_solution.x.array,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise RuntimeError(
            "Homogenized tangent requires the live solution to equal the "
            "accepted increment boundary."
        )
    lift = constraint.macro_gradient_lift()
    if not isinstance(lift, AffineMacroGradientLift):
        raise TypeError(
            "constraint.macro_gradient_lift() returned an unsupported record."
        )
    reduction = constraint.reduction(load_factor)
    if lift.values.shape[0] != reduction.full_size:
        raise RuntimeError(
            "Macro-gradient lift and converged affine reduction have different "
            "full-DOF layouts."
        )

    selected_options = linear_solver_options
    if selected_options is None:
        nonlinear_options = getattr(problem, "solver_options", None)
        selected_options = getattr(nonlinear_options, "linear_options", None)
        if selected_options is None:
            selected_options = getattr(nonlinear_options, "linear_solver", None)
    if selected_options is None:
        selected_options = solvers.LinearSolverOptions()
    if not isinstance(selected_options, solvers.LinearSolverOptions):
        raise TypeError(
            "linear_solver_options must be a solvers.LinearSolverOptions record."
        )

    full_tangent = None
    transformation = None
    reduced_tangent = None
    ksp = None
    full_direction = None
    full_force = None
    reduced_rhs = None
    reduced_correction = None
    full_correction = None
    reduced_residual = None
    columns = lift.values.shape[1]
    tangent = np.empty((columns, columns), dtype=float)
    reasons = []
    iterations = []
    residual_norms = []
    equilibrium_residuals = []
    try:
        full_tangent = fem_petsc.assemble_matrix(fem.form(jacobian_form))
        full_tangent.assemble()
        transformation = reduction.matrix(comm)
        reduced_tangent = full_tangent.PtAP(transformation)
        ksp = solvers.create_ksp(reduced_tangent.comm, selected_options)
        ksp.setOperators(reduced_tangent)
        full_direction = full_tangent.createVecRight()
        full_force = full_tangent.createVecLeft()
        reduced_rhs = transformation.createVecRight()
        reduced_correction = transformation.createVecRight()
        full_correction = transformation.createVecLeft()
        reduced_residual = transformation.createVecRight()
        for column in range(columns):
            full_direction.array[:] = lift.values[:, column]
            full_tangent.mult(full_direction, full_force)
            transformation.multTranspose(full_force, reduced_rhs)
            reduced_rhs.scale(-1.0)
            reduced_correction.set(0.0)
            ksp.solve(reduced_rhs, reduced_correction)
            reason = int(ksp.getConvergedReason())
            if reason <= 0:
                raise RuntimeError(
                    "Homogenized tangent condensation failed for macro "
                    f"component {lift.component_order[column]!r}: PETSc KSP "
                    f"reason {reason}."
                )
            reasons.append(reason)
            iterations.append(int(ksp.getIterationNumber()))
            residual_norms.append(float(ksp.getResidualNorm()))

            transformation.mult(reduced_correction, full_correction)
            full_direction.array[:] = (
                lift.values[:, column] + full_correction.array_r
            )
            full_tangent.mult(full_direction, full_force)
            tangent[:, column] = lift.values.T @ full_force.array_r
            transformation.multTranspose(full_force, reduced_residual)
            equilibrium_residuals.append(
                float(reduced_residual.norm())
                / max(float(full_force.norm()), np.finfo(float).tiny)
            )
    finally:
        for resource in (
            reduced_residual,
            full_correction,
            reduced_correction,
            reduced_rhs,
            full_force,
            full_direction,
            ksp,
            reduced_tangent,
            transformation,
            full_tangent,
        ):
            if resource is not None:
                resource.destroy()

    tangent /= lift.reference_volume
    tangent_norm = max(float(np.linalg.norm(tangent)), np.finfo(float).tiny)
    symmetry_error = float(np.linalg.norm(tangent - tangent.T) / tangent_norm)
    return HomogenizedAlgorithmicTangent(
        values=tangent,
        component_order=lift.component_order,
        start_load_factor=start_load_factor,
        load_factor=load_factor,
        reference_volume=lift.reference_volume,
        constraint_fingerprint=str(constraint.scientific_identity()["fingerprint"]),
        full_dofs=int(reduction.full_size),
        reduced_dofs=int(reduction.reduced_size),
        linear_solver=selected_options.summary(),
        linearization_state_basis=str(
            linearization_evidence["linearization_state_basis"]
        ),
        response_generation=int(linearization_evidence["response_generation"]),
        linearization_origin=(
            float(linearization_evidence["committed_load_factor"]),
            float(linearization_evidence["start_load_factor"]),
            float(linearization_evidence["target_load_factor"]),
        ),
        linear_solve_reasons=tuple(reasons),
        linear_solve_iterations=tuple(iterations),
        linear_solve_residual_norms=tuple(residual_norms),
        maximum_relative_equilibrium_sensitivity=max(equilibrium_residuals),
        relative_major_symmetry_error=symmetry_error,
    )


@dataclass
class PeriodicCellHistoryRecorder:
    """Collect lightweight RVE evidence at every accepted increment.

    Only macroscopic tensors and one preceding microscopic state are retained.
    Spatial field output may therefore remain sparse without losing the load
    history or macrohomogeneity audit.
    """

    properties: object
    constraint: object
    frames: list[HomogenizedFrame] = field(default_factory=list)
    hill_mandel: list[HillMandelIncrement] = field(default_factory=list)
    increment_info: list[object | None] = field(default_factory=list)
    _previous_snapshot: object | None = None

    def reset(self, snapshot) -> None:
        self.frames.clear()
        self.hill_mandel.clear()
        self.increment_info.clear()
        frame = _homogenize_snapshot(snapshot, self.properties, self.constraint)
        self.frames.append(frame)
        self.increment_info.append(None)
        self._previous_snapshot = snapshot

    def prepare_resume(self, snapshot) -> None:
        """Continue an existing accepted history from its last boundary."""

        if not self.frames:
            self.reset(snapshot)
            return
        if abs(self.frames[-1].load_factor - float(snapshot.load_factor)) > 1.0e-12:
            raise ValueError(
                "Periodic-cell recorder does not end at the accepted restart "
                "boundary. Restore its checkpoint state before continuing."
            )
        self._previous_snapshot = snapshot

    def accept(self, snapshot) -> None:
        if self._previous_snapshot is None:
            self.reset(snapshot)
            return
        current = _homogenize_snapshot(snapshot, self.properties, self.constraint)
        self.hill_mandel.append(
            hill_mandel_increment(
                self._previous_snapshot,
                snapshot,
                self.properties,
                constraint=self.constraint,
                start_frame=self.frames[-1],
                frame=current,
            )
        )
        self.frames.append(current)
        self.increment_info.append(getattr(snapshot, "solve_info", None))
        self._previous_snapshot = snapshot

    def checkpoint_state(self) -> dict[str, object]:
        """Return restartable lightweight RVE history.

        Spatial fields are intentionally excluded.  The accepted constitutive
        checkpoint reconstructs the one current microscopic snapshot needed to
        continue the next Hill--Mandel increment.
        """

        return {
            "schema": "agentfem.periodic-cell-history.v1",
            "frames": [item.as_dict() for item in self.frames],
            "hill_mandel": [item.as_dict() for item in self.hill_mandel],
            "increment_info": [
                None if item is None else item.as_dict()
                for item in self.increment_info
            ],
        }

    def snapshot_runtime_state(self) -> dict[str, object]:
        """Capture in-memory recorder state for failure-atomic restoration."""

        return {
            "frames": list(self.frames),
            "hill_mandel": list(self.hill_mandel),
            "increment_info": list(self.increment_info),
            "previous_snapshot": self._previous_snapshot,
        }

    def restore_runtime_state(self, state) -> None:
        """Restore an in-memory state captured before a failed restart."""

        self.frames[:] = state["frames"]
        self.hill_mandel[:] = state["hill_mandel"]
        self.increment_info[:] = state["increment_info"]
        self._previous_snapshot = state["previous_snapshot"]

    def restore_checkpoint_state(self, record, *, current_snapshot) -> None:
        """Restore history and attach it to the reconstructed accepted state."""

        if record.get("schema") != "agentfem.periodic-cell-history.v1":
            raise ValueError("Unsupported periodic-cell history checkpoint schema.")
        from ..solvers import AffineLoadIncrementInfo

        frames = [HomogenizedFrame.from_dict(item) for item in record["frames"]]
        hill = [HillMandelIncrement.from_dict(item) for item in record["hill_mandel"]]
        increment_info = [
            None if item is None else AffineLoadIncrementInfo.from_dict(item)
            for item in record["increment_info"]
        ]
        if not frames or len(hill) != len(frames) - 1:
            raise ValueError(
                "Periodic-cell checkpoint requires one frame per accepted "
                "boundary and one fewer Hill-Mandel increment."
            )
        if len(increment_info) != len(frames):
            raise ValueError(
                "Periodic-cell checkpoint increment evidence is not frame-aligned."
            )
        if abs(frames[-1].load_factor - float(current_snapshot.load_factor)) > 1.0e-12:
            raise ValueError(
                "Periodic-cell checkpoint history does not end at the restored "
                "accepted load factor."
            )
        self.frames[:] = frames
        self.hill_mandel[:] = hill
        self.increment_info[:] = increment_info
        self._previous_snapshot = current_snapshot

    def summary(self) -> dict[str, object]:
        return {
            "kind": "periodic_cell_accepted_increment_history",
            "frame_count": len(self.frames),
            "increment_count": len(self.hill_mandel),
            "convergence_record_count": sum(
                item is not None for item in self.increment_info
            ),
            "spatial_output_independent": True,
            "hill_mandel_measure": (
                "trapezoidal first-Piola work over accepted compatible states"
            ),
        }


@dataclass
class LiveFiniteStrainCellFields:
    """Derived cell fields refreshed from active Explicit state at output time."""

    fields: tuple[object, ...]
    _evaluators: tuple[object, ...]

    def update(self) -> tuple[object, ...]:
        for field, evaluator in zip(self.fields, self._evaluators, strict=True):
            field.interpolate(evaluator)
            field.x.scatter_forward()
        return self.fields

    def __iter__(self):
        return iter(self.fields)

    def summary(self) -> dict[str, object]:
        return {
            "kind": "live_finite_strain_cell_fields",
            "variables": tuple(field.name for field in self.fields),
            "update": "active_state_at_saved_explicit_frame",
            "location": "DG0_cell_sample",
        }


def finite_strain_cell_fields(
    displacement,
    properties,
    *,
    variables=("F", "E", "GREEN", "P", "S", "MISES", "J", "SENER", "EVOL"),
    pressure=None,
    velocity=None,
    density=None,
) -> tuple[object, ...]:
    """Create requested standard P0 finite-strain cell fields.

    ``E`` follows finite-strain output convention and resolves to logarithmic
    strain ``LE``. Green--Lagrange strain remains available explicitly as
    ``GREEN``. Fields are centroid samples except ``EVOL``, which is assembled
    as the reference-element integral of ``J``.
    """

    function = getattr(displacement, "value", displacement)
    domain = function.function_space.mesh
    F = hyperelasticity.deformation_gradient(function)
    E = hyperelasticity.green_lagrange_strain(function)
    J = ufl.det(F)
    if isinstance(properties, hyperelasticity.MixedNeoHookeanProperties):
        if pressure is None:
            raise ValueError(
                "Mixed finite-strain output requires the independent pressure field."
            )
        pressure_function = getattr(pressure, "value", pressure)
        P = hyperelasticity.mixed_first_piola(function, pressure_function, properties)
        sigma = hyperelasticity.mixed_cauchy_stress(
            function, pressure_function, properties
        )
        psi = hyperelasticity.mixed_strain_energy_density(
            function, pressure_function, properties
        )
    else:
        pressure_function = None
        P = hyperelasticity.first_piola(function, properties)
        sigma = hyperelasticity.cauchy_stress(function, properties)
        psi = hyperelasticity.strain_energy_density(function, properties)
    if isinstance(properties, hyperelasticity.SaintVenantKirchhoffProperties):
        from ..constitutive.geometric_elasticity import embedded_gradient

        F = embedded_gradient(F, properties)
        E = (F.T * F - ufl.Identity(3)) / 2
        J = ufl.det(F)
        S2 = properties.lambda_ * ufl.tr(E) * ufl.Identity(3) + 2 * properties.mu * E
        P = F * S2
        sigma = P * F.T / J
    identity = ufl.Identity(F.ufl_shape[0])
    deviator = sigma - ufl.tr(sigma) / 3.0 * identity
    von_mises = ufl.sqrt(1.5 * ufl.inner(deviator, deviator))
    requested = resolve_field_variables(variables, finite_strain=True)
    kinetic_density = None
    if any(variable.key == "KED" for variable in requested):
        if velocity is None:
            raise ValueError("KED output requires the current velocity field.")
        velocity_function = getattr(velocity, "value", velocity)
        selected_density = (
            getattr(properties, "density", None) if density is None else density
        )
        if selected_density is None:
            raise ValueError("KED output requires a material or explicit density.")
        kinetic_density = (
            0.5
            * selected_density
            * ufl.inner(
                velocity_function,
                velocity_function,
            )
        )
    sampled_F = None
    fields = []
    for variable in requested:
        if variable.key in {"U", "V", "A"}:
            continue
        if variable.key == "F":
            field = _cell_sample(F, domain, variable.key)
            sampled_F = field
        elif variable.key == "LE":
            if sampled_F is None:
                sampled_F = _cell_sample(F, domain, "F")
            field = _logarithmic_strain_field(sampled_F, variable.key)
        elif variable.key == "GREEN":
            field = _cell_sample(E, domain, variable.key)
        elif variable.key == "P":
            field = _cell_sample(P, domain, variable.key)
        elif variable.key == "PRESSURE":
            if pressure_function is None:
                raise ValueError(
                    "PRESSURE is available only for a mixed displacement-pressure material."
                )
            field = _cell_sample(pressure_function, domain, variable.key)
        elif variable.key == "S":
            field = _cell_sample(sigma, domain, variable.key)
        elif variable.key == "MISES":
            field = _cell_sample(von_mises, domain, variable.key)
        elif variable.key == "J":
            field = _cell_sample(J, domain, variable.key)
        elif variable.key == "SENER":
            field = _cell_sample(psi, domain, variable.key)
        elif variable.key == "KED":
            field = _cell_sample(kinetic_density, domain, variable.key)
        elif variable.key == "EVOL":
            field = _current_element_volume(J, domain, name=variable.key)
        else:
            raise NotImplementedError(
                f"Finite-strain output does not provide {variable.key!r}."
            )
        fields.append(field)
    return tuple(fields)


def accepted_finite_strain_cell_fields(
    snapshot,
    *,
    variables=("F", "E", "GREEN", "P", "S", "MISES", "J", "SENER", "EVOL"),
) -> tuple[object, ...] | None:
    """Recover fields owned by an accepted stateful constitutive snapshot.

    Returning ``None`` means that the snapshot does not advertise a
    provider-owned quadrature response and the caller may use the ordinary
    displacement/material expression route. Once ``F`` is present, missing
    requested constitutive fields fail explicitly rather than being silently
    recomputed from a history-free material law.
    """

    stored = dict(getattr(snapshot, "fields", {}))
    deformation_gradient = stored.get("F")
    if deformation_gradient is None or not hasattr(
        deformation_gradient, "owned_physical_weights"
    ):
        return None
    requested = resolve_field_variables(variables, finite_strain=True)
    F_values = np.asarray(deformation_gradient.values, dtype=float)
    if F_values.ndim != 3 or F_values.shape[1:] != (3, 3):
        raise ValueError(
            "Accepted finite-strain deformation gradients require shape "
            "(integration_points, 3, 3)."
        )

    derived: dict[str, object] = {}

    def quadrature_from_values(name: str, values, *, value_shape=()):
        reference = deformation_gradient
        domain = reference.function.function_space.mesh
        element = basix.ufl.quadrature_element(
            domain.basix_cell(),
            value_shape=tuple(value_shape),
            points=reference.points,
            weights=reference.weights,
        )
        from ..constitutive.quadrature import QuadratureField

        selected = QuadratureField(
            function=fem.Function(fem.functionspace(domain, element), name=name),
            points=np.asarray(reference.points, dtype=float).copy(),
            weights=np.asarray(reference.weights, dtype=float).copy(),
            value_shape=tuple(value_shape),
        )
        selected.assign(values)
        return selected

    def derived_field(key: str):
        if key in derived:
            return derived[key]
        if key == "GREEN":
            values = 0.5 * (
                np.einsum("...ji,...jk->...ik", F_values, F_values)
                - np.eye(3)
            )
            result = quadrature_from_values(key, values, value_shape=(3, 3))
        elif key == "LE":
            values = np.empty_like(F_values)
            for index, gradient in enumerate(F_values):
                eigenvalues, eigenvectors = np.linalg.eigh(gradient @ gradient.T)
                if np.any(eigenvalues <= 0.0):
                    raise ValueError(
                        "Accepted logarithmic strain requires positive principal "
                        "stretches at every integration point."
                    )
                values[index] = (
                    eigenvectors
                    @ np.diag(0.5 * np.log(eigenvalues))
                    @ eigenvectors.T
                )
            result = quadrature_from_values(key, values, value_shape=(3, 3))
        elif key == "J":
            values = np.linalg.det(F_values)
            if np.any(values <= 0.0):
                raise ValueError(
                    "Accepted deformation Jacobian requires J > 0 at every "
                    "integration point."
                )
            result = quadrature_from_values(key, values)
        elif key == "MISES" and "S" in stored:
            stress = np.asarray(stored["S"].values, dtype=float)
            mean = np.trace(stress, axis1=1, axis2=2) / 3.0
            deviator = stress - mean[:, None, None] * np.eye(3)
            values = np.sqrt(
                np.maximum(0.0, 1.5 * np.sum(deviator * deviator, axis=(1, 2)))
            )
            result = quadrature_from_values(key, values)
        else:
            raise KeyError(key)
        derived[key] = result
        return result

    output = []
    for variable in requested:
        key = variable.key
        if key in {"U", "V", "A"}:
            continue
        if key == "EVOL":
            function = getattr(snapshot.solution, "value", snapshot.solution)
            J = ufl.det(ufl.Identity(3) + ufl.grad(function))
            output.append(
                _current_element_volume(J, function.function_space.mesh, name=key)
            )
            continue
        source = stored.get(key)
        if source is None and key in {"LE", "GREEN", "J", "MISES"}:
            source = derived_field(key)
        if source is None or not hasattr(source, "cell_average"):
            raise NotImplementedError(
                f"Accepted constitutive snapshot does not provide {key!r}; "
                "stateful output will not reconstruct it from a different "
                "material law."
            )
        output.append(source.cell_average(name=key))
    return tuple(output)


def finite_strain_dynamic_cell_fields(
    displacement,
    velocity,
    properties,
    *,
    variables=("SENER", "KED", "J"),
    pressure=None,
    density=None,
) -> LiveFiniteStrainCellFields:
    """Create reusable SED/KED/stress fields for Explicit saved frames.

    The returned object owns compiled DOLFINx expressions that reference the
    active displacement and velocity Functions. ``ExplicitDynamicsStep``
    recognizes it inside ``fields=`` and calls ``update()`` immediately before
    every time-series write.
    """

    function = getattr(displacement, "value", displacement)
    velocity_function = getattr(velocity, "value", velocity)
    if velocity_function.function_space.mesh is not function.function_space.mesh:
        raise ValueError("Dynamic displacement and velocity must share one mesh.")
    domain = function.function_space.mesh
    F = hyperelasticity.deformation_gradient(function)
    green = hyperelasticity.green_lagrange_strain(function)
    J = ufl.det(F)
    if isinstance(properties, hyperelasticity.MixedNeoHookeanProperties):
        if pressure is None:
            raise ValueError("Mixed dynamic fields require the independent pressure.")
        pressure_function = getattr(pressure, "value", pressure)
        P = hyperelasticity.mixed_first_piola(function, pressure_function, properties)
        sigma = hyperelasticity.mixed_cauchy_stress(
            function, pressure_function, properties
        )
        psi = hyperelasticity.mixed_strain_energy_density(
            function, pressure_function, properties
        )
    else:
        P = hyperelasticity.first_piola(function, properties)
        sigma = hyperelasticity.cauchy_stress(function, properties)
        psi = hyperelasticity.strain_energy_density(function, properties)
    if isinstance(properties, hyperelasticity.SaintVenantKirchhoffProperties):
        from ..constitutive.geometric_elasticity import embedded_gradient

        F = embedded_gradient(F, properties)
        green = (F.T * F - ufl.Identity(3)) / 2
        J = ufl.det(F)
        S2 = (
            properties.lambda_ * ufl.tr(green) * ufl.Identity(3)
            + 2 * properties.mu * green
        )
        P = F * S2
        sigma = P * F.T / J
    selected_density = (
        getattr(properties, "density", None) if density is None else density
    )
    kinetic = (
        None
        if selected_density is None
        else 0.5 * selected_density * ufl.inner(velocity_function, velocity_function)
    )
    identity = ufl.Identity(F.ufl_shape[0])
    deviator = sigma - ufl.tr(sigma) / 3.0 * identity
    expressions = {
        "F": F,
        "GREEN": green,
        "P": P,
        "S": sigma,
        "MISES": ufl.sqrt(1.5 * ufl.inner(deviator, deviator)),
        "J": J,
        "SENER": psi,
        "KED": kinetic,
    }
    requested = resolve_field_variables(variables, finite_strain=True)
    outputs = []
    evaluators = []
    for variable in requested:
        if variable.location != "cells":
            raise ValueError(
                f"Live finite-strain derived fields require cell variables, got {variable.key}."
            )
        if variable.key not in expressions or expressions[variable.key] is None:
            if variable.key == "KED":
                raise ValueError("KED output requires a material or explicit density.")
            raise NotImplementedError(
                f"Live finite-strain output does not provide {variable.key!r}."
            )
        expression = expressions[variable.key]
        shape = tuple(expression.ufl_shape)
        element = ("DG", 0) if not shape else ("DG", 0, shape)
        space = fem.functionspace(domain, element)
        output = fem.Function(space, name=variable.key)
        from ..constitutive.quadrature import _cell_expression
        evaluator = _cell_expression(expression, space.element.interpolation_points)
        outputs.append(output)
        evaluators.append(evaluator)
    live = LiveFiniteStrainCellFields(tuple(outputs), tuple(evaluators))
    live.update()
    return live


def homogenize_periodic_cell(
    displacement,
    properties,
    *,
    pressure=None,
    accepted_fields=None,
    macro_deformation_gradient,
    cell_reference_volume: float,
    load_factor: float,
) -> HomogenizedFrame:
    """Return volume-normalized macroscopic finite-strain response.

    Voids carry zero stress. Integrals are therefore over the solid mesh but
    divided by the complete periodic-cell volume, matching an RVE effective
    stress rather than a matrix-phase average.
    """

    function = getattr(displacement, "value", displacement)
    domain = function.function_space.mesh
    dx = ufl.dx(domain=domain)
    selected_fields = {} if accepted_fields is None else dict(accepted_fields)
    local_provider_owned = all(
        name in selected_fields for name in ("F", "P", "S", "SENER")
    )
    provider_flags = tuple(domain.comm.allgather(local_provider_owned))
    if len(set(provider_flags)) != 1:
        raise RuntimeError(
            "Accepted constitutive response availability differs across MPI ranks."
        )
    provider_owned = bool(provider_flags[0])
    Fbar = np.asarray(macro_deformation_gradient, dtype=float)
    if Fbar.shape == (2, 2):
        accepted_F = selected_fields.get("F")
        accepted_shape = tuple(
            getattr(getattr(accepted_F, "function", None), "ufl_shape", ())
        )
        if (
            int(domain.geometry.dim) != 2
            or not provider_owned
            or accepted_shape != (3, 3)
        ):
            raise ValueError(
                "A 2x2 macro_deformation_gradient is supported only for a "
                "two-dimensional provider-owned plane-strain response with "
                "embedded 3x3 accepted quadrature fields."
            )
        embedded = np.eye(3, dtype=float)
        embedded[:2, :2] = Fbar
        Fbar = embedded
    if (
        Fbar.shape != (3, 3)
        or not np.all(np.isfinite(Fbar))
        or np.linalg.det(Fbar) <= 0.0
    ):
        raise ValueError(
            "macro_deformation_gradient must be a finite positive-J 3x3 "
            "matrix, or an eligible provider-owned 2D plane-strain 2x2 matrix."
        )
    if not np.isfinite(cell_reference_volume) or cell_reference_volume <= 0.0:
        raise ValueError("cell_reference_volume must be finite and positive.")

    F = hyperelasticity.deformation_gradient(function)
    J = ufl.det(F)
    elastic_energy_integral = None
    hardening_energy_integral = None
    plastic_dissipation_integral = None
    if provider_owned:
        Fq = selected_fields["F"]
        Pq = selected_fields["P"]
        Sq = selected_fields["S"]
        energy_q = selected_fields["SENER"]
        component_presence = tuple(
            name in selected_fields for name in ("ELENER", "HARDENER")
        )
        if any(component_presence) and not all(component_presence):
            raise ValueError(
                "Accepted stored-energy decomposition requires both ELENER "
                "and HARDENER."
            )
        component_fields = (
            {
                "ELENER": selected_fields["ELENER"],
                "HARDENER": selected_fields["HARDENER"],
            }
            if all(component_presence)
            else {}
        )
        dissipation_field = selected_fields.get("PDENER")
        accepted_response_fields = (
            ("F", Fq),
            ("P", Pq),
            ("S", Sq),
            ("SENER", energy_q),
            *component_fields.items(),
            *(
                (("PDENER", dissipation_field),)
                if dissipation_field is not None
                else ()
            ),
        )
        local_problem = None
        try:
            for name, value in accepted_response_fields:
                if not hasattr(value, "owned_values") or not hasattr(
                    value, "owned_physical_weights"
                ):
                    raise TypeError(
                        f"accepted_fields[{name!r}] must preserve "
                        "QuadratureField metadata."
                    )
                if value.function.function_space.mesh is not domain:
                    raise ValueError(
                        f"accepted_fields[{name!r}] belongs to another mesh."
                    )
                if not np.array_equal(value.points, Fq.points) or not np.array_equal(
                    value.weights,
                    Fq.weights,
                ):
                    raise ValueError(
                        "Accepted quadrature response fields do not share one "
                        "integration rule."
                    )
            weights = Fq.owned_physical_weights()
            F_values = np.asarray(Fq.owned_values, dtype=float)
            P_values = np.asarray(Pq.owned_values, dtype=float)
            S_values = np.asarray(Sq.owned_values, dtype=float)
            if (
                F_values.shape[1:] != (3, 3)
                or P_values.shape[1:] != (3, 3)
                or S_values.shape[1:] != (3, 3)
            ):
                raise ValueError(
                    "Accepted finite-strain provider tensors must use the "
                    "common embedded 3x3 representation."
                )
            energy_values = np.asarray(
                energy_q.owned_values,
                dtype=float,
            ).reshape(-1)
            component_values = {
                name: np.asarray(value.owned_values, dtype=float).reshape(-1)
                for name, value in component_fields.items()
            }
            dissipation_values = (
                None
                if dissipation_field is None
                else np.asarray(
                    dissipation_field.owned_values, dtype=float
                ).reshape(-1)
            )
            if not (
                len(F_values)
                == len(P_values)
                == len(S_values)
                == len(energy_values)
                == len(weights)
                and all(
                    len(values) == len(weights)
                    for values in component_values.values()
                )
                and (
                    dissipation_values is None
                    or len(dissipation_values) == len(weights)
                )
            ):
                raise ValueError(
                    "Accepted quadrature response fields are not point-aligned."
                )
            if component_values and not np.allclose(
                component_values["ELENER"] + component_values["HARDENER"],
                energy_values,
                rtol=2.0e-12,
                atol=2.0e-14
                * max(1.0, float(np.max(np.abs(energy_values), initial=0.0))),
            ):
                raise ValueError(
                    "Accepted ELENER and HARDENER fields do not sum to SENER."
                )
            if dissipation_values is not None:
                dissipation_tolerance = 256.0 * np.finfo(float).eps * max(
                    1.0,
                    float(np.max(np.abs(dissipation_values), initial=0.0)),
                )
                if np.any(dissipation_values < -dissipation_tolerance):
                    raise ValueError("Accepted PDENER values must be nonnegative.")
            determinants = np.linalg.det(F_values)
            if np.any(determinants <= 0.0):
                raise ValueError(
                    "Accepted quadrature deformation gradients require J > 0."
                )
        except Exception as exc:
            local_problem = f"{type(exc).__name__}: {exc}"
        problems = domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(
                f"Rank {rank}: invalid accepted quadrature response: "
                f"{problems[rank]}"
            )
        reference_solid_volume = float(domain.comm.allreduce(float(np.sum(weights))))
        current_solid_volume = float(
            domain.comm.allreduce(float(np.sum(weights * determinants)))
        )
        P_integral = np.asarray(
            domain.comm.allreduce(
                np.tensordot(weights, P_values, axes=(0, 0))
            ),
            dtype=float,
        )
        sigma_integral = np.asarray(
            domain.comm.allreduce(
                np.tensordot(weights * determinants, S_values, axes=(0, 0))
            ),
            dtype=float,
        )
        energy_integral = float(
            domain.comm.allreduce(float(np.dot(weights, energy_values)))
        )
        if component_fields:
            elastic_energy_integral = float(
                domain.comm.allreduce(
                    float(np.dot(weights, component_values["ELENER"]))
                )
            )
            hardening_energy_integral = float(
                domain.comm.allreduce(
                    float(np.dot(weights, component_values["HARDENER"]))
                )
            )
        if dissipation_values is not None:
            plastic_dissipation_integral = float(
                domain.comm.allreduce(
                    float(np.dot(weights, dissipation_values))
                )
            )
    elif isinstance(properties, hyperelasticity.MixedNeoHookeanProperties):
        if pressure is None:
            raise ValueError(
                "Mixed periodic homogenization requires the independent pressure field."
            )
        pressure_function = getattr(pressure, "value", pressure)
        P = hyperelasticity.mixed_first_piola(
            function, pressure_function, properties
        )
        sigma = hyperelasticity.mixed_cauchy_stress(
            function, pressure_function, properties
        )
        psi = hyperelasticity.mixed_strain_energy_density(
            function, pressure_function, properties
        )
    elif not provider_owned:
        P = hyperelasticity.first_piola(function, properties)
        sigma = hyperelasticity.cauchy_stress(function, properties)
        psi = hyperelasticity.strain_energy_density(function, properties)
    if not provider_owned:
        reference_solid_volume = float(integral(ufl.as_ufl(1.0), measure=dx))
        current_solid_volume = float(integral(J, measure=dx))
        P_integral = np.asarray(integral(P, measure=dx), dtype=float)
        sigma_integral = np.asarray(integral(J * sigma, measure=dx), dtype=float)
        energy_integral = float(integral(psi, measure=dx))
        elastic_energy_integral = energy_integral
        hardening_energy_integral = 0.0
    Pbar = P_integral / cell_reference_volume
    Jbar = float(np.linalg.det(Fbar))
    sigma_bar = sigma_integral / (Jbar * cell_reference_volume)
    P_from_sigma = Jbar * sigma_bar @ np.linalg.inv(Fbar).T
    green = 0.5 * (Fbar.T @ Fbar - np.eye(3))
    logarithmic = _logarithmic_strain(Fbar)
    return HomogenizedFrame(
        load_factor=float(load_factor),
        deformation_gradient=Fbar,
        green_lagrange_strain=green,
        logarithmic_strain=logarithmic,
        first_piola_stress=Pbar,
        cauchy_stress=sigma_bar,
        deformation_jacobian=Jbar,
        strain_energy_density=energy_integral / cell_reference_volume,
        solid_reference_fraction=reference_solid_volume / cell_reference_volume,
        solid_current_fraction=current_solid_volume / (Jbar * cell_reference_volume),
        stress_consistency_error=float(np.max(np.abs(Pbar - P_from_sigma))),
        elastic_energy_density=(
            None
            if elastic_energy_integral is None
            else elastic_energy_integral / cell_reference_volume
        ),
        hardening_energy_density=(
            None
            if hardening_energy_integral is None
            else hardening_energy_integral / cell_reference_volume
        ),
        plastic_dissipation_density=(
            None
            if plastic_dissipation_integral is None
            else plastic_dissipation_integral / cell_reference_volume
        ),
    )


def homogenize_periodic_path(
    snapshots,
    properties,
    *,
    constraint,
) -> tuple[HomogenizedFrame, ...]:
    """Homogenize every saved state of an affine periodic-cell analysis."""

    selected = tuple(snapshots)
    if not selected:
        raise ValueError("homogenize_periodic_path requires saved snapshots.")
    return tuple(
        _homogenize_snapshot(snapshot, properties, constraint)
        for snapshot in selected
    )


def cauchy_stress_invariants(
    stress,
    *,
    relative_tolerance: float = 1.0e-12,
) -> StressStateInvariants:
    """Return triaxiality and normalized Lode state from a 3D Cauchy tensor.

    The normalized Lode convention is ``+1`` in axisymmetric tension, ``0``
    in pure shear, and ``-1`` in axisymmetric compression.  Hydrostatic and
    zero states have no defined Lode angle or triaxiality.
    """

    selected = np.asarray(stress, dtype=float)
    if selected.shape != (3, 3) or not np.all(np.isfinite(selected)):
        raise ValueError("stress must be one finite 3x3 Cauchy tensor.")
    tolerance = float(relative_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("relative_tolerance must be finite and positive.")
    symmetry_error = float(np.max(np.abs(selected - selected.T)))
    scale = max(float(np.linalg.norm(selected)), np.finfo(float).tiny)
    if symmetry_error > tolerance * scale:
        raise ValueError(
            "Cauchy stress is not symmetric within relative_tolerance; "
            f"relative skew={symmetry_error / scale:.3e}."
        )
    symmetric = 0.5 * (selected + selected.T)
    mean = float(np.trace(symmetric) / 3.0)
    deviator = symmetric - mean * np.eye(3)
    q = float(np.sqrt(max(0.0, 1.5 * np.sum(deviator * deviator))))
    j3 = float(np.linalg.det(deviator))
    stress_scale = max(float(np.linalg.norm(symmetric)), np.finfo(float).tiny)
    if q <= tolerance * stress_scale:
        return StressStateInvariants(
            mean,
            q,
            j3,
            None,
            None,
            False,
            symmetry_error,
        )
    argument = float(np.clip(13.5 * j3 / q**3, -1.0, 1.0))
    lode = float(1.0 - 2.0 / np.pi * np.arccos(argument))
    return StressStateInvariants(
        mean,
        q,
        j3,
        mean / q,
        lode,
        True,
        symmetry_error,
    )


def hill_mandel_increment(
    start_snapshot,
    snapshot,
    properties,
    *,
    constraint,
    start_frame: HomogenizedFrame | None = None,
    frame: HomogenizedFrame | None = None,
) -> HillMandelIncrement:
    """Compare microscopic and macroscopic first-Piola work increments.

    This finite-strain evidence uses the same trapezoidal stress rule at both
    scales.  It is the discrete compatible-state form of the Hill--Mandel
    condition for a quasistatic periodic/affine cell without body-force or
    inertia power terms.
    """

    if float(snapshot.load_factor) <= float(start_snapshot.load_factor):
        raise ValueError("Hill-Mandel increments require increasing load factors.")
    first = (
        _homogenize_snapshot(start_snapshot, properties, constraint)
        if start_frame is None
        else start_frame
    )
    second = (
        _homogenize_snapshot(snapshot, properties, constraint)
        if frame is None
        else frame
    )
    start_u = getattr(start_snapshot.solution, "value", start_snapshot.solution)
    end_u = getattr(snapshot.solution, "value", snapshot.solution)
    domain = start_u.function_space.mesh
    if end_u.function_space.mesh is not domain:
        raise ValueError("Hill-Mandel snapshots must share one mesh.")
    start_fields = getattr(start_snapshot, "fields", {})
    end_fields = getattr(snapshot, "fields", {})
    local_provider_owned = all(
        name in start_fields and name in end_fields for name in ("F", "P")
    )
    provider_flags = tuple(domain.comm.allgather(local_provider_owned))
    if len(set(provider_flags)) != 1:
        raise RuntimeError(
            "Hill-Mandel snapshot field availability differs across MPI ranks."
        )
    provider_owned = bool(provider_flags[0])
    if provider_owned:
        local_problem = None
        try:
            F0q, F1q = start_fields["F"], end_fields["F"]
            P0q, P1q = start_fields["P"], end_fields["P"]
            selected = (F0q, F1q, P0q, P1q)
            if any(
                item.function.function_space.mesh is not domain for item in selected
            ):
                raise ValueError("Hill-Mandel quadrature fields use another mesh.")
            if any(
                not np.array_equal(item.points, F0q.points)
                or not np.array_equal(item.weights, F0q.weights)
                for item in selected[1:]
            ):
                raise ValueError(
                    "Hill-Mandel quadrature snapshots do not share one "
                    "integration rule."
                )
            weights = F0q.owned_physical_weights()
            values = 0.5 * (P0q.owned_values + P1q.owned_values) * (
                F1q.owned_values - F0q.owned_values
            )
            if len(values) != len(weights):
                raise ValueError(
                    "Hill-Mandel quadrature snapshots are not point-aligned."
                )
        except Exception as exc:
            local_problem = f"{type(exc).__name__}: {exc}"
        problems = domain.comm.allgather(local_problem)
        if any(problem is not None for problem in problems):
            rank = next(
                index for index, problem in enumerate(problems) if problem is not None
            )
            raise RuntimeError(
                f"Rank {rank}: invalid Hill-Mandel quadrature snapshots: "
                f"{problems[rank]}"
            )
        local_work = float(np.dot(weights, np.sum(values, axis=(1, 2))))
        microscopic = float(domain.comm.allreduce(local_work)) / float(
            constraint.reference_cell_volume
        )
    else:
        start_pressure = start_fields.get("PRESSURE")
        end_pressure = end_fields.get("PRESSURE")
        P0 = _first_piola_expression(start_u, properties, pressure=start_pressure)
        P1 = _first_piola_expression(end_u, properties, pressure=end_pressure)
        F0 = hyperelasticity.deformation_gradient(start_u)
        F1 = hyperelasticity.deformation_gradient(end_u)
        microscopic = float(
            integral(
                0.5 * ufl.inner(P0 + P1, F1 - F0),
                measure=ufl.dx(domain=domain),
            )
        ) / float(constraint.reference_cell_volume)
    macroscopic = float(
        0.5
        * np.sum(
            (first.first_piola_stress + second.first_piola_stress)
            * (second.deformation_gradient - first.deformation_gradient)
        )
    )
    residual = microscopic - macroscopic
    scale = max(abs(microscopic), abs(macroscopic), np.finfo(float).tiny)
    return HillMandelIncrement(
        float(start_snapshot.load_factor),
        float(snapshot.load_factor),
        microscopic,
        macroscopic,
        residual,
        abs(residual) / scale,
    )


def hill_mandel_periodic_path(
    snapshots,
    properties,
    *,
    constraint,
    frames=None,
) -> tuple[HillMandelIncrement, ...]:
    """Evaluate Hill--Mandel evidence between consecutive saved states."""

    selected = tuple(snapshots)
    selected_frames = (
        homogenize_periodic_path(selected, properties, constraint=constraint)
        if frames is None
        else tuple(frames)
    )
    if len(selected) != len(selected_frames):
        raise ValueError("snapshots and frames must have the same length.")
    return tuple(
        hill_mandel_increment(
            selected[index - 1],
            selected[index],
            properties,
            constraint=constraint,
            start_frame=selected_frames[index - 1],
            frame=selected_frames[index],
        )
        for index in range(1, len(selected))
    )


def _homogenize_snapshot(snapshot, properties, constraint) -> HomogenizedFrame:
    return homogenize_periodic_cell(
        snapshot.solution,
        properties,
        pressure=getattr(snapshot, "fields", {}).get("PRESSURE"),
        accepted_fields=getattr(snapshot, "fields", {}),
        macro_deformation_gradient=(
            constraint.measured_deformation_gradient(snapshot.solution)
            if hasattr(constraint, "measured_deformation_gradient")
            else constraint.deformation_gradient_at(snapshot.load_factor)
        ),
        cell_reference_volume=constraint.reference_cell_volume,
        load_factor=snapshot.load_factor,
    )


def _first_piola_expression(displacement, properties, *, pressure=None):
    function = getattr(displacement, "value", displacement)
    if isinstance(properties, hyperelasticity.MixedNeoHookeanProperties):
        if pressure is None:
            raise ValueError("Mixed Hill-Mandel evidence requires pressure fields.")
        pressure_function = getattr(pressure, "value", pressure)
        return hyperelasticity.mixed_first_piola(
            function,
            pressure_function,
            properties,
        )
    return hyperelasticity.first_piola(function, properties)


def finite_strain_diagnostics(
    displacement,
    *,
    constraint=None,
    quadrature_degree: int = 4,
) -> dict[str, object]:
    """Evaluate reusable physical checks for a finite-deformation solution."""

    function = getattr(displacement, "value", displacement)
    domain = function.function_space.mesh
    measures = hyperelasticity.kinematics(function)
    dx = ufl.dx(domain=domain)
    minimum_J, maximum_J = _quadrature_extrema(
        measures.jacobian,
        domain,
        degree=quadrature_degree,
    )
    dimension = int(function.ufl_shape[0])
    coefficients = np.asarray(function.x.array).reshape(-1, dimension)
    local_maximum = (
        0.0
        if coefficients.size == 0
        else float(np.max(np.linalg.norm(coefficients, axis=1)))
    )
    maximum_displacement = float(
        domain.comm.allreduce(local_maximum, op=_mpi_max())
    )
    reference_volume = float(integral(ufl.as_ufl(1.0), measure=dx))
    if reference_volume <= 0.0:
        raise ValueError("Finite-strain diagnostics require positive volume.")
    values: dict[str, object] = {
        "average_deformation_gradient": integral(
            measures.deformation_gradient,
            measure=dx,
        )
        / reference_volume,
        "average_J": integral(measures.jacobian, measure=dx)
        / reference_volume,
        "minimum_quadrature_J": minimum_J,
        "maximum_quadrature_J": maximum_J,
        "maximum_displacement": maximum_displacement,
    }
    if constraint is not None:
        measured = (
            constraint.measured_deformation_gradient(function)
            if hasattr(constraint, "measured_deformation_gradient")
            else None
        )
        values.update(
            {
                "nominal_deformation_gradient": constraint.deformation_gradient,
                "measured_macro_deformation_gradient": measured,
                "macro_control_prescribed_mask": np.asarray(
                    [
                        [0.0 if value is None else 1.0 for value in row]
                        for row in constraint.control_displacements
                    ],
                    dtype=float,
                ),
                "periodic_equation_max_error": constraint.mismatch(),
            }
        )
        if not getattr(constraint, "has_free_macro_dofs", False):
            values["target_deformation_gradient"] = constraint.deformation_gradient
    return values


def write_homogenized_history(
    path: str | Path,
    frames,
    *,
    hill_mandel=(),
    increment_info=(),
) -> Path:
    """Write an exact, compact NumPy history for plotting and ML reuse."""

    selected = tuple(frames)
    if not selected:
        raise ValueError("write_homogenized_history requires at least one frame.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stress_states = tuple(
        cauchy_stress_invariants(frame.cauchy_stress) for frame in selected
    )
    hill = _aligned_hill_mandel(selected, hill_mandel)
    convergence = _aligned_increment_evidence(selected, increment_info)
    np.savez_compressed(
        output,
        load_factor=np.asarray([frame.load_factor for frame in selected]),
        deformation_gradient=np.asarray(
            [frame.deformation_gradient for frame in selected]
        ),
        green_lagrange_strain=np.asarray(
            [frame.green_lagrange_strain for frame in selected]
        ),
        logarithmic_strain=np.asarray(
            [frame.logarithmic_strain for frame in selected]
        ),
        first_piola_stress=np.asarray(
            [frame.first_piola_stress for frame in selected]
        ),
        cauchy_stress=np.asarray([frame.cauchy_stress for frame in selected]),
        deformation_jacobian=np.asarray(
            [frame.deformation_jacobian for frame in selected]
        ),
        strain_energy_density=np.asarray(
            [frame.strain_energy_density for frame in selected]
        ),
        elastic_energy_density=np.asarray(
            [
                np.nan
                if frame.elastic_energy_density is None
                else frame.elastic_energy_density
                for frame in selected
            ]
        ),
        hardening_energy_density=np.asarray(
            [
                np.nan
                if frame.hardening_energy_density is None
                else frame.hardening_energy_density
                for frame in selected
            ]
        ),
        plastic_dissipation_density=np.asarray(
            [
                np.nan
                if frame.plastic_dissipation_density is None
                else frame.plastic_dissipation_density
                for frame in selected
            ]
        ),
        solid_reference_fraction=np.asarray(
            [frame.solid_reference_fraction for frame in selected]
        ),
        solid_current_fraction=np.asarray(
            [frame.solid_current_fraction for frame in selected]
        ),
        stress_consistency_error=np.asarray(
            [frame.stress_consistency_error for frame in selected]
        ),
        mean_cauchy_stress=np.asarray(
            [state.mean_stress for state in stress_states]
        ),
        von_mises_cauchy_stress=np.asarray(
            [state.von_mises_stress for state in stress_states]
        ),
        stress_triaxiality=np.asarray(
            [np.nan if state.triaxiality is None else state.triaxiality for state in stress_states]
        ),
        normalized_lode_parameter=np.asarray(
            [
                np.nan
                if state.normalized_lode_parameter is None
                else state.normalized_lode_parameter
                for state in stress_states
            ]
        ),
        stress_state_defined=np.asarray(
            [state.deviatoric_state_defined for state in stress_states],
            dtype=bool,
        ),
        hill_mandel_microscopic_work_density=np.asarray(
            [item[0] for item in hill]
        ),
        hill_mandel_macroscopic_work_density=np.asarray(
            [item[1] for item in hill]
        ),
        hill_mandel_residual=np.asarray([item[2] for item in hill]),
        hill_mandel_relative_error=np.asarray([item[3] for item in hill]),
        accepted_increment_defined=np.asarray(
            [item[0] for item in convergence], dtype=bool
        ),
        accepted_increment_size=np.asarray([item[1] for item in convergence]),
        accepted_newton_iterations=np.asarray([item[2] for item in convergence]),
        accepted_residual_norm=np.asarray([item[3] for item in convergence]),
        accepted_periodic_equation_mismatch=np.asarray(
            [item[4] for item in convergence]
        ),
        accepted_attempt=np.asarray([item[5] for item in convergence]),
    )
    return output


def write_homogenized_csv(
    path: str | Path,
    frames,
    *,
    hill_mandel=(),
    increment_info=(),
) -> Path:
    """Write flattened macro tensors in a human-readable table."""

    selected = tuple(frames)
    if not selected:
        raise ValueError("write_homogenized_csv requires at least one frame.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stress_states = tuple(
        cauchy_stress_invariants(frame.cauchy_stress) for frame in selected
    )
    hill = _aligned_hill_mandel(selected, hill_mandel)
    convergence = _aligned_increment_evidence(selected, increment_info)
    tensor_names = (
        "deformation_gradient",
        "green_lagrange_strain",
        "logarithmic_strain",
        "first_piola_stress",
        "cauchy_stress",
    )
    component_names = tuple(f"{i + 1}{j + 1}" for i in range(3) for j in range(3))
    header = ["load_factor"]
    for tensor in tensor_names:
        header.extend(f"{tensor}_{component}" for component in component_names)
    header.extend(
        (
            "deformation_jacobian",
            "strain_energy_density",
            "elastic_energy_density",
            "hardening_energy_density",
            "plastic_dissipation_density",
            "solid_reference_fraction",
            "solid_current_fraction",
            "stress_consistency_error",
            "mean_cauchy_stress",
            "von_mises_cauchy_stress",
            "stress_triaxiality",
            "normalized_lode_parameter",
            "stress_state_defined",
            "hill_mandel_microscopic_work_density",
            "hill_mandel_macroscopic_work_density",
            "hill_mandel_residual",
            "hill_mandel_relative_error",
            "accepted_increment_defined",
            "accepted_increment_size",
            "accepted_newton_iterations",
            "accepted_residual_norm",
            "accepted_periodic_equation_mismatch",
            "accepted_attempt",
        )
    )
    rows = []
    for index, frame in enumerate(selected):
        state = stress_states[index]
        row = [frame.load_factor]
        for tensor in tensor_names:
            row.extend(np.asarray(getattr(frame, tensor)).reshape(-1))
        row.extend(
            (
                frame.deformation_jacobian,
                frame.strain_energy_density,
                (
                    np.nan
                    if frame.elastic_energy_density is None
                    else frame.elastic_energy_density
                ),
                (
                    np.nan
                    if frame.hardening_energy_density is None
                    else frame.hardening_energy_density
                ),
                (
                    np.nan
                    if frame.plastic_dissipation_density is None
                    else frame.plastic_dissipation_density
                ),
                frame.solid_reference_fraction,
                frame.solid_current_fraction,
                frame.stress_consistency_error,
                state.mean_stress,
                state.von_mises_stress,
                np.nan if state.triaxiality is None else state.triaxiality,
                (
                    np.nan
                    if state.normalized_lode_parameter is None
                    else state.normalized_lode_parameter
                ),
                float(state.deviatoric_state_defined),
                *hill[index],
                *convergence[index],
            )
        )
        rows.append(row)
    np.savetxt(
        output,
        np.asarray(rows, dtype=float),
        delimiter=",",
        header=",".join(header),
        comments="",
    )
    return output


def _aligned_hill_mandel(frames, increments):
    selected = tuple(increments)
    if selected and len(selected) != len(frames) - 1:
        raise ValueError("Hill-Mandel increments must connect consecutive frames.")
    if not selected:
        return tuple((np.nan, np.nan, np.nan, np.nan) for _ in frames)
    return (
        (0.0, 0.0, 0.0, 0.0),
        *tuple(
            (
                item.microscopic_work_density,
                item.macroscopic_work_density,
                item.residual,
                item.relative_error,
            )
            for item in selected
        ),
    )


def _aligned_increment_evidence(frames, increment_info):
    """Align accepted-solve evidence with macro frames.

    The initial state has no nonlinear increment.  Missing evidence remains
    explicit through the leading boolean and NaN numerical values in files;
    result histories use a zero placeholder plus the same validity channel.
    """

    selected = tuple(increment_info)
    if selected and len(selected) == len(frames) - 1:
        selected = (None, *selected)
    if selected and len(selected) != len(frames):
        raise ValueError(
            "Accepted-increment evidence must align with frames or connect "
            "consecutive frames."
        )
    if not selected:
        selected = (None,) * len(frames)

    aligned = []
    for item in selected:
        if item is None:
            aligned.append((False, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        start = _evidence_value(item, "start_load_factor")
        end = _evidence_value(item, "load_factor")
        aligned.append(
            (
                True,
                float(end) - float(start),
                float(_evidence_value(item, "iterations")),
                float(_evidence_value(item, "residual_norm")),
                float(_evidence_value(item, "equation_mismatch")),
                float(_evidence_value(item, "attempt", default=1)),
            )
        )
    return tuple(aligned)


def _evidence_value(item, name: str, *, default=None):
    if isinstance(item, dict):
        value = item.get(name, default)
    else:
        value = getattr(item, name, default)
    if value is None:
        raise ValueError(f"Accepted-increment evidence is missing {name!r}.")
    return value


def _cell_sample(expression, domain, name: str):
    shape = tuple(expression.ufl_shape)
    element = ("DG", 0) if not shape else ("DG", 0, shape)
    space = fem.functionspace(domain, element)
    output = fem.Function(space, name=name)
    from ..constitutive.quadrature import _cell_expression
    evaluator = _cell_expression(expression, space.element.interpolation_points)
    output.interpolate(evaluator)
    return output


def _current_element_volume(J, domain, *, name="EVOL"):
    import dolfinx.fem.petsc as fem_petsc
    space = fem.functionspace(domain, ("DG", 0))
    output = fem.Function(space, name=name)
    test = ufl.TestFunction(space)
    vector = fem_petsc.assemble_vector(
        fem.form(test * J * ufl.dx(domain=domain))
    )
    owned_size = int(
        space.dofmap.index_map.size_local
        * space.dofmap.index_map_bs
    )
    if vector.array_r.size != owned_size:
        raise RuntimeError(
            "Element-volume vector does not match the owned DG0 dof count."
        )
    output.x.array[:owned_size] = vector.array_r
    output.x.scatter_forward()
    vector.destroy()
    return output


def _logarithmic_strain_field(deformation_gradient, name: str):
    """Return DG0 spatial Hencky strain ``log(V)`` from a DG0 ``F`` field."""

    space = deformation_gradient.function_space
    output = fem.Function(space, name=name)
    dimension = deformation_gradient.ufl_shape[0]
    values = np.asarray(deformation_gradient.x.array).reshape(
        -1,
        dimension,
        dimension,
    )
    logarithmic = np.empty_like(values)
    for index, F in enumerate(values):
        eigenvalues, eigenvectors = np.linalg.eigh(F @ F.T)
        if np.any(eigenvalues <= 0.0):
            raise ValueError("Logarithmic strain requires positive principal stretches.")
        logarithmic[index] = (
            eigenvectors
            @ np.diag(0.5 * np.log(eigenvalues))
            @ eigenvectors.T
        )
    output.x.array[:] = logarithmic.reshape(-1)
    output.x.scatter_forward()
    return output


def _logarithmic_strain(F: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(F.T @ F)
    if np.any(eigenvalues <= 0.0):
        raise ValueError("Logarithmic strain requires a positive-definite F.T F.")
    return eigenvectors @ np.diag(0.5 * np.log(eigenvalues)) @ eigenvectors.T


def _quadrature_extrema(expression, domain, *, degree: int) -> tuple[float, float]:
    from .quantities import quadrature_extrema

    return quadrature_extrema(expression, domain, degree=degree)


def _mpi_max():
    from mpi4py import MPI

    return MPI.MAX
