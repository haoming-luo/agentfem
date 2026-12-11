# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Contracts for future Abaqus UMAT/UHYPER interoperability.

This module deliberately defines and validates the material-point boundary;
it does not claim that arbitrary Abaqus user subroutines can already be
executed by AgentFEM.  A real bridge additionally needs quadrature-state
storage, a global constitutive driver, compiler/ABI adapters, and reference
comparisons against Abaqus.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import re
from typing import Mapping, Protocol, runtime_checkable

import numpy as np


_STATE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _real_material_array(value, *, label):
    """Reject unsupported complex data before conversion can discard it."""
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must be real; complex material data are not supported.")
    return np.asarray(value, dtype=float)


def _real_material_scalar(value, *, label):
    selected = _real_material_array(value, label=label)
    if selected.ndim != 0 or not np.isfinite(selected):
        raise ValueError(f"{label} must be a finite real scalar.")
    return float(selected)


@dataclass(frozen=True)
class MaterialStateVariable:
    """One named entry in a solver-neutral material state vector."""

    name: str
    shape: tuple[int, ...] = ()
    initial_value: object = 0.0
    unit: str | None = None
    description: str = "User material internal variable."
    output_name: str | None = None

    def __post_init__(self) -> None:
        if not _STATE_NAME.fullmatch(self.name):
            raise ValueError(
                "Material state names must start with a letter and contain only "
                "letters, digits, or underscores."
            )
        shape = tuple(int(value) for value in self.shape)
        if any(value <= 0 for value in shape):
            raise ValueError("Material state shapes must contain positive dimensions.")
        initial = _real_material_array(self.initial_value, label="initial_value")
        if not np.all(np.isfinite(initial)):
            raise ValueError("Material state initial_value must be finite.")
        if shape:
            if initial.ndim == 0:
                initial = np.full(shape, float(initial), dtype=float)
            elif initial.shape != shape:
                raise ValueError(
                    "A tensor material state initial_value must be scalar or "
                    f"have the declared shape {shape}."
                )
            normalized_initial: float | tuple[float, ...] = tuple(
                float(value) for value in initial.reshape(-1)
            )
        else:
            if initial.size != 1:
                raise ValueError(
                    "A scalar material state initial_value must contain one value."
                )
            normalized_initial = float(initial.reshape(-1)[0])
        if not str(self.description).strip():
            raise ValueError("Material state descriptions must not be empty.")
        if self.output_name is not None and not _STATE_NAME.fullmatch(self.output_name):
            raise ValueError("Material state output_name must be a valid field name.")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "initial_value", normalized_initial)

    @cached_property
    def size(self) -> int:
        return prod(self.shape)

    def initial_values(self) -> np.ndarray:
        """Return the declared initial value flattened in schema order."""

        if not self.shape:
            return np.asarray([self.initial_value], dtype=float)
        return np.asarray(self.initial_value, dtype=float).reshape(-1)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "shape": self.shape,
            "size": self.size,
            "initial_value": (
                self.initial_value
                if not self.shape
                else np.asarray(self.initial_value, dtype=float)
                .reshape(self.shape)
                .tolist()
            ),
            "unit": self.unit,
            "description": self.description,
            "output_name": self.output_name,
        }


@dataclass(frozen=True)
class MaterialStateSchema:
    """Named layout for portable, auditable material internal variables."""

    name: str
    variables: tuple[MaterialStateVariable, ...] = ()
    version: str = "0.1.0"

    def __post_init__(self) -> None:
        if not str(self.name).strip() or not str(self.version).strip():
            raise ValueError("Material state schema name and version are required.")
        variables = tuple(self.variables)
        if any(not isinstance(item, MaterialStateVariable) for item in variables):
            raise TypeError("Material state schema variables must be definitions.")
        names = tuple(item.name for item in variables)
        if len(set(names)) != len(names):
            raise ValueError("Material state schema names must be unique.")
        output_names = tuple(item.output_name or item.name for item in variables)
        if len(set(output_names)) != len(output_names):
            raise ValueError(
                "Material state output names must be unique within one schema."
            )
        object.__setattr__(self, "variables", variables)

    @cached_property
    def size(self) -> int:
        return sum(item.size for item in self.variables)

    @property
    def identity(self) -> str:
        return f"{self.name}@{self.version}"

    def initial_state(self) -> np.ndarray:
        values = [item.initial_values() for item in self.variables]
        return np.concatenate(values) if values else np.empty(0, dtype=float)

    def validate(self, state, *, label: str = "material state") -> np.ndarray:
        values = _real_material_array(state, label=label).reshape(-1)
        if len(values) != self.size:
            raise ValueError(
                f"{label} has {len(values)} values but schema {self.identity!r} "
                f"requires {self.size}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{label} must contain finite values.")
        return values.copy()

    def unpack(self, state) -> dict[str, np.ndarray | float]:
        values = self.validate(state)
        unpacked: dict[str, np.ndarray | float] = {}
        offset = 0
        for item in self.variables:
            selected = values[offset : offset + item.size]
            unpacked[item.name] = (
                float(selected[0])
                if not item.shape
                else selected.reshape(item.shape).copy()
            )
            offset += item.size
        return unpacked

    def summary(self) -> dict[str, object]:
        return {
            "kind": "material_state_schema",
            "identity": self.identity,
            "size": self.size,
            "variables": tuple(item.summary() for item in self.variables),
        }


@dataclass(frozen=True)
class MaterialTangentConvention:
    """Declared stress/kinematic pair represented by a material Jacobian.

    A numerical array is not a constitutive tangent until the stress measure,
    kinematic perturbation, configuration, storage and shear convention are
    known.  This declaration is shared by native materials and adapters.
    """

    stress_measure: str
    kinematic_measure: str
    configuration: str
    storage: str
    component_order: tuple[str, ...]
    shear_convention: str = "tensor"
    objective_rate: str = "not_applicable"
    symmetric: bool = True

    def __post_init__(self) -> None:
        stress = self.stress_measure.lower()
        kinematic = self.kinematic_measure.lower()
        configuration = self.configuration.lower()
        storage = self.storage.lower()
        shear = self.shear_convention.lower()
        objective = self.objective_rate.lower()
        allowed_pairs = {
            ("first_piola", "deformation_gradient", "reference"),
            ("second_piola", "green_lagrange_strain", "reference"),
            ("cauchy", "small_strain", "reference"),
            ("cauchy", "rate_of_deformation", "current"),
            ("kirchhoff", "rate_of_deformation", "current"),
        }
        if (stress, kinematic, configuration) not in allowed_pairs:
            raise ValueError(
                "Unsupported stress/kinematic/configuration tangent convention."
            )
        if storage not in {"matrix_6x6", "matrix_9x9", "tensor_3x3x3x3"}:
            raise ValueError("Unsupported material tangent storage.")
        order = tuple(str(value) for value in self.component_order)
        expected = 6 if storage == "matrix_6x6" else 9
        if storage != "tensor_3x3x3x3" and len(order) != expected:
            raise ValueError(
                f"{storage} requires {expected} declared component labels."
            )
        if len(set(order)) != len(order):
            raise ValueError("Material tangent component labels must be unique.")
        if storage == "matrix_6x6" and stress == "first_piola":
            raise ValueError("First-Piola tangents require all nine components.")
        if shear not in {"tensor", "engineering", "not_applicable"}:
            raise ValueError("Unsupported material tangent shear convention.")
        if kinematic == "rate_of_deformation" and objective == "not_applicable":
            raise ValueError(
                "A spatial rate tangent must declare its objective-rate convention."
            )
        if kinematic != "rate_of_deformation" and objective != "not_applicable":
            raise ValueError(
                "Objective rates apply only to rate-of-deformation tangents."
            )
        object.__setattr__(self, "stress_measure", stress)
        object.__setattr__(self, "kinematic_measure", kinematic)
        object.__setattr__(self, "configuration", configuration)
        object.__setattr__(self, "storage", storage)
        object.__setattr__(self, "component_order", order)
        object.__setattr__(self, "shear_convention", shear)
        object.__setattr__(self, "objective_rate", objective)

    @property
    def array_shape(self) -> tuple[int, ...]:
        return {
            "matrix_6x6": (6, 6),
            "matrix_9x9": (9, 9),
            "tensor_3x3x3x3": (3, 3, 3, 3),
        }[self.storage]

    def validate(self, tangent) -> np.ndarray:
        values = _real_material_array(tangent, label="Material tangent")
        if values.shape != self.array_shape or not np.all(np.isfinite(values)):
            raise ValueError(
                f"Material tangent must be a finite array with shape "
                f"{self.array_shape} for {self.storage}."
            )
        return values.copy()

    @classmethod
    def abaqus_umat(cls) -> "MaterialTangentConvention":
        return cls(
            stress_measure="kirchhoff",
            kinematic_measure="rate_of_deformation",
            configuration="current",
            storage="matrix_6x6",
            component_order=("11", "22", "33", "12", "13", "23"),
            shear_convention="engineering",
            objective_rate="abaqus_umat_corotational",
            symmetric=False,
        )

    @classmethod
    def first_piola_deformation_gradient(cls) -> "MaterialTangentConvention":
        return cls(
            stress_measure="first_piola",
            kinematic_measure="deformation_gradient",
            configuration="reference",
            storage="matrix_9x9",
            component_order=tuple(f"{i}{j}" for i in range(1, 4) for j in range(1, 4)),
            shear_convention="not_applicable",
            symmetric=False,
        )

    def summary(self) -> dict[str, object]:
        return {
            "kind": "material_tangent_convention",
            "stress_measure": self.stress_measure,
            "kinematic_measure": self.kinematic_measure,
            "configuration": self.configuration,
            "storage": self.storage,
            "array_shape": self.array_shape,
            "component_order": self.component_order,
            "shear_convention": self.shear_convention,
            "objective_rate": self.objective_rate,
            "symmetric": self.symmetric,
        }


@dataclass(frozen=True)
class MaterialPointInput:
    """Solver-neutral finite-strain input for one material-point update."""

    deformation_gradient_old: np.ndarray
    deformation_gradient_new: np.ndarray
    time: float
    time_increment: float
    properties: np.ndarray
    state_old: np.ndarray
    state_schema: MaterialStateSchema | None = None
    temperature: float | None = None
    temperature_increment: float | None = None
    field_variables: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("deformation_gradient_old", "deformation_gradient_new"):
            value = _real_material_array(getattr(self, name), label=name)
            if value.shape != (3, 3) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite 3x3 matrix.")
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                determinant = np.linalg.det(value)
            if not np.isfinite(determinant) or determinant <= 0.0:
                raise ValueError(f"{name} must have a finite positive determinant.")
            object.__setattr__(self, name, value.copy())
        for name in ("time", "time_increment"):
            object.__setattr__(self, name, _real_material_scalar(getattr(self, name), label=name))
        if self.time_increment <= 0.0:
            raise ValueError("Material-point time_increment must be positive.")
        for name in ("properties", "state_old"):
            if name == "state_old" and self.state_schema is not None:
                if not isinstance(self.state_schema, MaterialStateSchema):
                    raise TypeError("state_schema must be a MaterialStateSchema.")
                # validate already checks real, finite values and owns a copy.
                value = self.state_schema.validate(self.state_old, label=name)
                object.__setattr__(self, name, value)
                continue
            value = _real_material_array(getattr(self, name), label=name).reshape(-1)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain finite values.")
            object.__setattr__(self, name, value.copy())
        for name in ("temperature", "temperature_increment"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _real_material_scalar(value, label=name))
        if self.field_variables is not None:
            fields = _real_material_array(self.field_variables, label="field_variables").reshape(-1)
            if not np.all(np.isfinite(fields)):
                raise ValueError("field_variables must contain finite values.")
            object.__setattr__(self, "field_variables", fields.copy())


@dataclass(frozen=True)
class MaterialPointOutput:
    """Constitutive response returned to a nonlinear finite-element driver."""

    cauchy_stress: np.ndarray
    consistent_tangent: np.ndarray
    state_new: np.ndarray
    strain_energy_density: float | None = None
    suggested_time_scale: float = 1.0
    tangent_convention: MaterialTangentConvention | None = None
    state_schema: MaterialStateSchema | None = None
    stored_energy_density_components: Mapping[str, float] = field(default_factory=dict)
    dissipation_density_increment: float | None = None

    def __post_init__(self) -> None:
        stress = _real_material_array(self.cauchy_stress, label="cauchy_stress")
        if self.dissipation_density_increment is not None:
            value = _real_material_scalar(self.dissipation_density_increment, label="dissipation_density_increment")
            if not np.isfinite(value):
                raise ValueError(
                    "dissipation_density_increment must be finite when provided."
                )
            object.__setattr__(self, "dissipation_density_increment", value)
        tangent = _real_material_array(self.consistent_tangent, label="consistent_tangent")
        state = _real_material_array(self.state_new, label="state_new").reshape(-1)
        if stress.shape != (3, 3) or not np.all(np.isfinite(stress)):
            raise ValueError("cauchy_stress must be a finite 3x3 tensor.")
        if not _symmetric_tensors(stress):
            raise ValueError("cauchy_stress must be symmetric.")
        if self.tangent_convention is None:
            if tangent.shape != (6, 6) or not np.all(np.isfinite(tangent)):
                raise ValueError(
                    "An undeclared legacy consistent_tangent must be a finite "
                    "6x6 matrix."
                )
        else:
            if not isinstance(self.tangent_convention, MaterialTangentConvention):
                raise TypeError(
                    "tangent_convention must be a MaterialTangentConvention."
                )
            tangent = self.tangent_convention.validate(tangent)
        if not np.all(np.isfinite(state)):
            raise ValueError("state_new must contain finite values.")
        if self.state_schema is not None:
            if not isinstance(self.state_schema, MaterialStateSchema):
                raise TypeError("state_schema must be a MaterialStateSchema.")
            state = self.state_schema.validate(state, label="state_new")
        if self.strain_energy_density is not None:
            object.__setattr__(self, "strain_energy_density", _real_material_scalar(self.strain_energy_density, label="strain_energy_density"))
        components = {}
        for name, value in self.stored_energy_density_components.items():
            key = str(name).strip().upper()
            if not key or not _STATE_NAME.fullmatch(key):
                raise ValueError(
                    "Stored-energy component names must use result-variable syntax."
                )
            selected = _real_material_scalar(value, label=f"Stored-energy component {key!r}")
            if not np.isfinite(selected):
                raise ValueError(f"Stored-energy component {key!r} must be finite.")
            if key in components:
                raise ValueError(f"Duplicate stored-energy component {key!r}.")
            components[key] = selected
        if components and self.strain_energy_density is None:
            raise ValueError("Stored-energy components require strain_energy_density.")
        # Scalar contract with the same asymmetric tolerance as np.isclose;
        # avoid allocating/reducing arrays for every integration point.
        energy_scale = abs(float(self.strain_energy_density or 0.0))
        if components and not (
            abs(sum(components.values()) - float(self.strain_energy_density))
            <= 2.0e-14 * max(1.0, energy_scale) + 2.0e-12 * energy_scale
        ):
            raise ValueError(
                "Stored-energy components must sum to strain_energy_density."
            )
        selected_scale = _real_material_scalar(self.suggested_time_scale, label="suggested_time_scale")
        if selected_scale <= 0.0:
            raise ValueError("suggested_time_scale must be finite and positive.")
        object.__setattr__(self, "suggested_time_scale", selected_scale)
        object.__setattr__(self, "cauchy_stress", stress.copy())
        object.__setattr__(self, "consistent_tangent", tangent.copy())
        object.__setattr__(self, "state_new", state.copy())
        object.__setattr__(
            self,
            "stored_energy_density_components",
            components.copy(),
        )

    @property
    def global_newton_contract_complete(self) -> bool:
        return self.tangent_convention is not None and self.state_schema is not None

    def require_global_newton_contract(self) -> "MaterialPointOutput":
        """Fail closed before a global Newton driver consumes ambiguous data."""

        missing = []
        if self.tangent_convention is None:
            missing.append("tangent_convention")
        if self.state_schema is None:
            missing.append("state_schema")
        if missing:
            raise ValueError(
                "Material-point output cannot enter a global Newton solve until "
                f"it declares {', '.join(missing)}."
            )
        return self

    def summary(self) -> dict[str, object]:
        return {
            "kind": "material_point_output",
            "global_newton_contract_complete": self.global_newton_contract_complete,
            "tangent_convention": (
                None
                if self.tangent_convention is None
                else self.tangent_convention.summary()
            ),
            "state_schema": (
                None if self.state_schema is None else self.state_schema.summary()
            ),
            "strain_energy_density_defined": self.strain_energy_density is not None,
            "dissipation_density_increment_defined": self.dissipation_density_increment
            is not None,
            "stored_energy_density_components": tuple(
                self.stored_energy_density_components
            ),
            "suggested_time_scale": self.suggested_time_scale,
        }


@dataclass(frozen=True)
class MaterialPointBatchInput:
    """Ordered finite-strain material-point updates for one atomic call.

    Providers may implement ``update_batch`` to evaluate all local integration
    points together.  The scalar ``update`` protocol remains the compatibility
    floor, so native, compiled, and learned materials share one public
    transaction without making batching mandatory.
    """

    points: tuple[MaterialPointInput, ...]

    def __post_init__(self) -> None:
        points = tuple(self.points)
        if not points:
            raise ValueError("A material-point batch must contain at least one point.")
        if any(not isinstance(point, MaterialPointInput) for point in points):
            raise TypeError(
                "Every material-point batch entry must be a MaterialPointInput."
            )
        object.__setattr__(self, "points", points)

    @property
    def point_count(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class MaterialPointBatchOutput:
    """Ordered responses from one finite-strain provider batch call."""

    responses: tuple[MaterialPointOutput, ...]

    def __post_init__(self) -> None:
        responses = tuple(self.responses)
        if not responses:
            raise ValueError("A material-point batch response must not be empty.")
        if any(not isinstance(item, MaterialPointOutput) for item in responses):
            raise TypeError(
                "Every material-point batch response must be a MaterialPointOutput."
            )
        object.__setattr__(self, "responses", responses)

    @property
    def point_count(self) -> int:
        return len(self.responses)


@runtime_checkable
class UserMaterial(Protocol):
    """Protocol implemented by native or adapted material-point models."""

    name: str
    state_schema: MaterialStateSchema
    tangent_convention: MaterialTangentConvention

    def update(self, point: MaterialPointInput) -> MaterialPointOutput:
        """Advance one integration point and return stress, state, and tangent."""


@runtime_checkable
class BatchedUserMaterial(UserMaterial, Protocol):
    """Optional vectorized extension of the scalar finite-strain contract."""

    def update_batch(
        self,
        request: MaterialPointBatchInput,
    ) -> MaterialPointBatchOutput:
        """Advance one ordered local batch without committing global state."""


def _validated_material_response(
    material: UserMaterial,
    point: MaterialPointInput,
    response: MaterialPointOutput,
) -> MaterialPointOutput:
    """Validate one already-computed response without evaluating it again."""

    if not isinstance(response, MaterialPointOutput):
        raise TypeError(
            "User material update methods must return MaterialPointOutput values."
        )
    response.require_global_newton_contract()
    if response.state_schema != material.state_schema:
        raise ValueError("Material response changed the declared state schema.")
    if response.tangent_convention != material.tangent_convention:
        raise ValueError("Material response changed the declared tangent convention.")
    material.state_schema.validate(response.state_new, label="state_new")
    return response


def validated_material_update(
    material: UserMaterial,
    point: MaterialPointInput,
) -> MaterialPointOutput:
    """Run one material update and verify the complete solver contract."""

    if not isinstance(material, UserMaterial):
        raise TypeError(
            "User material must declare name, state_schema, tangent_convention, "
            "and update()."
        )
    if point.state_schema is not None and (point.state_schema != material.state_schema):
        raise ValueError(
            "Material-point input state schema does not match the material."
        )
    material.state_schema.validate(point.state_old, label="state_old")
    return _validated_material_response(material, point, material.update(point))


def validated_material_batch_update(
    material: UserMaterial,
    request: MaterialPointBatchInput,
) -> MaterialPointBatchOutput:
    """Evaluate a provider batch, falling back to the scalar contract.

    The function validates all inputs before entering provider code and all
    outputs before returning any response.  It therefore composes with the
    quadrature driver's trial/commit/rollback transaction and never exposes a
    partially accepted batch.
    """

    if not isinstance(material, UserMaterial):
        raise TypeError(
            "User material must declare name, state_schema, tangent_convention, "
            "and update()."
        )
    if not isinstance(request, MaterialPointBatchInput):
        raise TypeError("request must be a MaterialPointBatchInput.")
    for point in request.points:
        if point.state_schema is not None and (
            point.state_schema != material.state_schema
        ):
            raise ValueError(
                "Material-point input state schema does not match the material."
            )
        material.state_schema.validate(point.state_old, label="state_old")

    if isinstance(material, BatchedUserMaterial):
        returned = material.update_batch(request)
        if isinstance(returned, MaterialPointBatchOutput):
            candidate = returned
        else:
            try:
                candidate = MaterialPointBatchOutput(tuple(returned))
            except TypeError as exc:
                raise TypeError(
                    "User material update_batch() must return "
                    "MaterialPointBatchOutput or an iterable of "
                    "MaterialPointOutput values."
                ) from exc
    else:
        candidate = MaterialPointBatchOutput(
            tuple(material.update(point) for point in request.points)
        )
    if candidate.point_count != request.point_count:
        raise ValueError(
            "Material batch response count does not match the request count."
        )
    return MaterialPointBatchOutput(
        tuple(
            _validated_material_response(material, point, response)
            for point, response in zip(
                request.points,
                candidate.responses,
                strict=True,
            )
        )
    )


def _symmetric_tensors(values):
    """Check finite (...,3,3) tensors without squaring dimensional magnitudes."""
    magnitude = np.max(np.abs(values), axis=(-2, -1), keepdims=True)
    normalized = np.divide(
        values, magnitude, out=np.zeros_like(values), where=magnitude != 0
    )
    skew = np.max(
        np.abs(normalized - np.swapaxes(normalized, -2, -1)), axis=(-2, -1)
    )
    return bool(np.all(skew <= 1e-10 * np.linalg.norm(normalized, axis=(-2, -1))))


class _MaterialInputMutationError(ValueError):
    """A verification contract error, never a recoverable constitutive trial."""


def _isolated_material_evaluation(point, update, array_names):
    candidate = replace(point)
    try:
        return update(candidate)
    finally:
        for name in array_names:
            expected, actual = getattr(point, name), getattr(candidate, name)
            if not np.array_equal(expected, actual):
                raise _MaterialInputMutationError(
                    f"AFM-MATERIAL-INPUT-MUTATION: update() modified {name}; "
                    "return new history in state_new without modifying the request."
                )


class _VerificationMaterial:
    """Isolate and audit verifier requests without taxing production updates.

    Frozen dataclasses do not freeze their NumPy arrays. Give the provider a
    fresh request on every evaluation, including the baseline, and refuse to
    label a mutated request as fixed-old-state differentiation. This checks
    observable input mutation, not arbitrary hidden state inside a provider.
    """

    def __init__(self, material):
        if not isinstance(material, UserMaterial):
            raise TypeError(
                "User material must declare name, state_schema, tangent_convention, "
                "and update()."
            )
        self.name = material.name
        self.state_schema = material.state_schema
        self.tangent_convention = material.tangent_convention
        self._material = material

    def update(self, point):
        return _isolated_material_evaluation(
            point,
            self._material.update,
            (
                "deformation_gradient_old",
                "deformation_gradient_new",
                "state_old",
                "properties",
                "field_variables",
            ),
        )


def _tangent_error_metrics(analytic, numerical):
    """Normalize before norms/subtraction so the verdict does not depend on units."""
    if not np.isfinite(analytic).all() or not np.isfinite(numerical).all():
        raise ValueError(
            "Tangent differences must be finite; check perturbation and units."
        )
    scale = max(
        float(np.max(np.abs(analytic), initial=0)),
        float(np.max(np.abs(numerical), initial=0)),
    )
    if scale == 0:
        return 0.0, 0.0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scaled_reference = numerical / scale
            difference = analytic / scale - scaled_reference
            denominator = max(
                float(np.linalg.norm(scaled_reference)), np.finfo(float).tiny
            )
            error = float(np.linalg.norm(difference) / denominator)
            absolute = float(np.max(np.abs(difference), initial=0) * scale)
    except FloatingPointError as exc:
        raise ValueError(
            "Tangent error is not representable; check perturbation and units."
        ) from exc
    return error, absolute


@dataclass(frozen=True)
class MaterialTangentCheck:
    """Numerical-differentiation evidence for one declared material tangent."""

    relative_error: float
    maximum_absolute_error: float
    relative_step: float
    tolerance: float
    accepted: bool
    convention: MaterialTangentConvention
    one_sided_components: tuple[str, ...] = ()

    def summary(self) -> dict[str, object]:
        return {
            "kind": "material_tangent_check",
            "method": (
                "mixed_difference_fixed_old_state"
                if self.one_sided_components
                else "central_difference_fixed_old_state"
            ),
            **(
                {"one_sided_components": list(self.one_sided_components)}
                if self.one_sided_components
                else {}
            ),
            "relative_error": self.relative_error,
            "maximum_absolute_error": self.maximum_absolute_error,
            "relative_step": self.relative_step,
            "tolerance": self.tolerance,
            "accepted": self.accepted,
            "convention": self.convention.summary(),
        }


def check_material_tangent(
    material: UserMaterial,
    point: MaterialPointInput,
    *,
    relative_step: float = 1.0e-7,
    tolerance: float = 1.0e-5,
) -> MaterialTangentCheck:
    """Compare a declared ``dP/dF`` against fixed-state finite differences.

    The old deformation gradient and committed internal state are held fixed
    for every perturbation. This checks the derivative of the discrete local
    update that a global Newton iteration would consume; it is not a comparison
    of continuum formulas evaluated along different material histories.
    When the negative perturbation would invert F, a forward difference is
    retained for that column and explicitly identified in the evidence.
    Requests are isolated and observable input-array mutation is rejected;
    this does not certify that a provider has no hidden mutable state.
    """

    step = float(relative_step)
    selected_tolerance = float(tolerance)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("relative_step must be finite and positive.")
    if not np.isfinite(selected_tolerance) or selected_tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive.")
    material = _VerificationMaterial(material)
    baseline = validated_material_update(material, point)
    convention = baseline.tangent_convention
    if (
        convention.stress_measure != "first_piola"
        or convention.kinematic_measure != "deformation_gradient"
        or convention.configuration != "reference"
        or convention.storage != "matrix_9x9"
    ):
        raise ValueError(
            "Direct material tangent checking currently requires a declared "
            "first-Piola/deformation-gradient 9x9 reference tangent. Spatial "
            "UMAT tangents require a separately verified convention transform."
        )
    standard_order = tuple(f"{i}{j}" for i in range(1, 4) for j in range(1, 4))
    if set(convention.component_order) != set(standard_order):
        raise ValueError(
            "First-Piola tangent component_order must contain every 3D component."
        )

    def first_piola(response, deformation_gradient) -> np.ndarray:
        selected = np.asarray(deformation_gradient, dtype=float)
        return (
            np.linalg.det(selected) * response.cauchy_stress @ np.linalg.inv(selected).T
        )

    base_gradient = point.deformation_gradient_new
    base_piola = first_piola(baseline, base_gradient)
    numerical = np.empty((9, 9), dtype=float)
    one_sided = []
    for column in range(9):
        row, component = divmod(column, 3)
        increment = step * max(1.0, abs(float(base_gradient[row, component])))
        plus = base_gradient.copy()
        minus = base_gradient.copy()
        plus[row, component] += increment
        minus[row, component] -= increment
        if (
            plus[row, component] == base_gradient[row, component]
            or minus[row, component] == base_gradient[row, component]
        ):
            raise ValueError(
                "Tangent perturbation is not representable; increase relative_step."
            )
        plus_response = validated_material_update(
            material,
            replace(point, deformation_gradient_new=plus),
        )
        plus_piola = first_piola(plus_response, plus)
        if np.linalg.det(minus) > 0.0:
            minus_response = validated_material_update(
                material,
                replace(point, deformation_gradient_new=minus),
            )
            minus_piola = first_piola(minus_response, minus)
            derivative = (plus_piola - minus_piola) / (2.0 * increment)
        else:
            derivative = (plus_piola - base_piola) / increment
            one_sided.append(standard_order[column])
        numerical[:, column] = derivative.reshape(-1)

    indices = np.asarray(
        [standard_order.index(label) for label in convention.component_order],
        dtype=int,
    )
    numerical = numerical[np.ix_(indices, indices)]
    analytic = np.asarray(baseline.consistent_tangent, dtype=float)
    relative_error, maximum_absolute_error = _tangent_error_metrics(analytic, numerical)
    return MaterialTangentCheck(
        relative_error=relative_error,
        maximum_absolute_error=maximum_absolute_error,
        relative_step=step,
        tolerance=selected_tolerance,
        accepted=relative_error <= selected_tolerance,
        convention=convention,
        one_sided_components=tuple(one_sided),
    )


@dataclass(frozen=True)
class AbaqusUserMaterialBridge:
    """Truthful capability description for an intended UMAT/UHYPER adapter."""

    kind: str
    source: str
    material_name: str
    property_count: int
    state_variable_count: int = 0
    tensor_order: str = "11,22,33,12,13,23"
    status: str = "adapter_specification"

    def __post_init__(self) -> None:
        kind = self.kind.upper()
        if kind not in {"UMAT", "UHYPER"}:
            raise ValueError("Abaqus user-material kind must be UMAT or UHYPER.")
        if not self.source:
            raise ValueError("Abaqus user-material source must be named.")
        if self.property_count < 0 or self.state_variable_count < 0:
            raise ValueError("Property and state-variable counts cannot be negative.")
        object.__setattr__(self, "kind", kind)

    @property
    def executable(self) -> bool:
        """Return false until a compiled adapter and global driver exist."""

        return False

    def summary(self) -> dict[str, object]:
        tangent = MaterialTangentConvention.abaqus_umat()
        return {
            "kind": "abaqus_user_material_bridge",
            "interface": self.kind,
            "source": self.source,
            "material_name": self.material_name,
            "property_count": self.property_count,
            "state_variable_count": self.state_variable_count,
            "tensor_order": self.tensor_order,
            "tangent_convention": (tangent.summary() if self.kind == "UMAT" else None),
            "status": self.status,
            "executable": self.executable,
            "required_runtime": (
                "quadrature state driver",
                "compiler/ABI adapter",
                "Abaqus-to-AgentFEM tensor and rotation semantics",
                "consistent-tangent verification",
            ),
        }


@dataclass(frozen=True)
class UserMaterialInspectionIssue:
    """One stable finding from source-only user-material inspection."""

    code: str
    severity: str
    message: str

    def summary(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class UserMaterialSourceFile:
    """One content-addressed source in a user-material source graph."""

    path: Path
    logical_path: str
    source_sha256: str
    include_files: tuple[str, ...] = ()

    def summary(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "logical_path": self.logical_path,
            "source_sha256": self.source_sha256,
            "include_files": list(self.include_files),
        }


@dataclass(frozen=True)
class UserMaterialIncludeEdge:
    """One Fortran INCLUDE relation and its resolution status."""

    source: str
    declaration: str
    target: str
    status: str

    def summary(self) -> dict[str, str]:
        return {
            "source": self.source,
            "declaration": self.declaration,
            "target": self.target,
            "status": self.status,
        }


@dataclass(frozen=True)
class UserMaterialSourceGraph:
    """Recursive identity of project-owned Fortran material sources."""

    root: Path
    files: tuple[UserMaterialSourceFile, ...]
    edges: tuple[UserMaterialIncludeEdge, ...]
    fingerprint: str
    runtime_includes: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.issues and all(
            item.status in {"resolved", "runtime_provided"} for item in self.edges
        )

    def summary(self) -> dict[str, object]:
        return {
            "schema": "agentfem.user-material-source-graph",
            "schema_version": "0.1.0",
            "root": str(self.root),
            "fingerprint": self.fingerprint,
            "complete": self.complete,
            "files": [item.summary() for item in self.files],
            "edges": [item.summary() for item in self.edges],
            "runtime_includes": list(self.runtime_includes),
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class AbaqusUserMaterialInspection:
    """Source inventory that selects a migration route without executing code."""

    source: str
    source_sha256: str
    source_graph: UserMaterialSourceGraph
    interface: str | None
    entrypoints: tuple[str, ...]
    includes: tuple[str, ...]
    abaqus_utility_calls: tuple[str, ...]
    project_calls: tuple[str, ...]
    external_calls: tuple[str, ...]
    missing_contract_symbols: tuple[str, ...]
    route: str
    findings: tuple[UserMaterialInspectionIssue, ...]

    @property
    def status(self) -> str:
        return (
            "manual_adaptation_required"
            if any(item.severity == "error" for item in self.findings)
            else "adapter_candidate"
        )

    def summary(self) -> dict[str, object]:
        return {
            "schema": "agentfem.abaqus-user-material-inspection",
            "schema_version": "0.1.0",
            "status": self.status,
            "source": self.source,
            "source_sha256": self.source_sha256,
            "source_graph": self.source_graph.summary(),
            "interface": self.interface,
            "entrypoints": list(self.entrypoints),
            "includes": list(self.includes),
            "abaqus_utility_calls": list(self.abaqus_utility_calls),
            "project_calls": list(self.project_calls),
            "external_calls": list(self.external_calls),
            "missing_contract_symbols": list(self.missing_contract_symbols),
            "recommended_route": self.route,
            "executable": False,
            "findings": [item.summary() for item in self.findings],
        }

    def format(self) -> str:
        lines = [
            f"Abaqus user-material inspection: {self.status}",
            f"  interface: {self.interface or '<not identified>'}",
            f"  route: {self.route}",
            f"  source SHA256: {self.source_sha256}",
            f"  source graph: {len(self.source_graph.files)} file(s), "
            f"{self.source_graph.fingerprint}",
        ]
        if self.abaqus_utility_calls:
            lines.append("  Abaqus utilities: " + ", ".join(self.abaqus_utility_calls))
        if self.project_calls:
            lines.append("  project calls: " + ", ".join(self.project_calls))
        if self.external_calls:
            lines.append("  unresolved calls: " + ", ".join(self.external_calls))
        if self.missing_contract_symbols:
            lines.append(
                "  missing contract symbols: "
                + ", ".join(self.missing_contract_symbols)
            )
        lines.extend(
            f"  [{item.severity}] {item.code}: {item.message}" for item in self.findings
        )
        return "\n".join(lines)


_ABAQUS_UTILITY_NAMES = {
    "GETENVVAR",
    "GETJOBNAME",
    "GETOUTDIR",
    "GETRANK",
    "GETVRM",
    "MATERIAL_LIB_MECH",
    "ROTSIG",
    "SINV",
    "SPRINC",
    "SPRIND",
    "STDB_ABQERR",
    "VGETVRM",
    "VSPRINC",
    "VSPRIND",
    "XIT",
    "XPLB_EXIT",
}

_REQUIRED_CONTRACT_SYMBOLS = {
    "VUMAT": {
        "NBLOCK",
        "NDIR",
        "NSHR",
        "NSTATEV",
        "NPROPS",
        "PROPS",
        "STRAININC",
        "STRESSOLD",
        "STRESSNEW",
        "STATEOLD",
        "STATENEW",
    },
    "UMAT": {
        "STRESS",
        "STATEV",
        "DDSDDE",
        "STRAN",
        "DSTRAN",
        "TIME",
        "DTIME",
        "PROPS",
        "NPROPS",
    },
    "UHYPER": {
        "BI1",
        "BI2",
        "AJ",
        "U",
        "UI1",
        "UI2",
        "UI3",
        "STATEV",
        "PROPS",
    },
}

_ABAQUS_RUNTIME_INCLUDES = {
    "ABA_PARAM.INC",
    "VABA_PARAM.INC",
}


def read_user_material_source_graph(source: str | Path) -> UserMaterialSourceGraph:
    """Resolve local Fortran INCLUDE files and fingerprint the complete asset.

    Abaqus-provided parameter headers remain explicit runtime dependencies.
    Project-owned includes are resolved relative to the declaring file. Missing
    files and cycles are retained as addressable issues rather than ignored.
    """

    root = Path(source).expanduser().resolve()
    if not root.is_file():
        raise FileNotFoundError(root)
    files: dict[Path, UserMaterialSourceFile] = {}
    edges: list[UserMaterialIncludeEdge] = []
    runtime_includes: list[str] = []
    issues: list[str] = []

    def logical(selected: Path) -> str:
        return Path(os.path.relpath(selected, root.parent)).as_posix()

    def declarations(text: str) -> tuple[str, ...]:
        return tuple(
            match.strip()
            for match in re.findall(
                r"(?im)^\s*(?:#\s*)?INCLUDE\s+['\"]([^'\"]+)['\"]",
                text,
            )
        )

    def visit(selected: Path, ancestry: tuple[Path, ...]) -> None:
        resolved = selected.expanduser().resolve()
        if resolved in files:
            return
        raw = resolved.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        selected_includes = declarations(text)
        files[resolved] = UserMaterialSourceFile(
            path=resolved,
            logical_path=logical(resolved),
            source_sha256=sha256(raw).hexdigest(),
            include_files=selected_includes,
        )
        for declaration in selected_includes:
            if Path(declaration).name.upper() in _ABAQUS_RUNTIME_INCLUDES:
                normalized = Path(declaration).name.upper()
                runtime_includes.append(normalized)
                edges.append(
                    UserMaterialIncludeEdge(
                        logical(resolved),
                        declaration,
                        normalized,
                        "runtime_provided",
                    )
                )
                continue
            candidate = Path(declaration).expanduser()
            if not candidate.is_absolute():
                candidate = resolved.parent / candidate
            candidate = candidate.resolve()
            target = logical(candidate)
            if candidate in ancestry or candidate == resolved:
                edges.append(
                    UserMaterialIncludeEdge(
                        logical(resolved), declaration, target, "cycle"
                    )
                )
                issues.append(
                    "AFM-USERMAT-INCLUDE-002: recursive include cycle: "
                    + " -> ".join(
                        logical(item) for item in (*ancestry, resolved, candidate)
                    )
                    + "."
                )
                continue
            if not candidate.is_file():
                edges.append(
                    UserMaterialIncludeEdge(
                        logical(resolved), declaration, target, "missing"
                    )
                )
                issues.append(
                    f"AFM-USERMAT-INCLUDE-001: {logical(resolved)} references "
                    f"missing include {declaration!r}."
                )
                continue
            edges.append(
                UserMaterialIncludeEdge(
                    logical(resolved), declaration, target, "resolved"
                )
            )
            visit(candidate, (*ancestry, resolved))

    visit(root, ())
    payload = {
        "root": logical(root),
        "files": [
            {
                "logical_path": item.logical_path,
                "source_sha256": item.source_sha256,
                "include_files": list(item.include_files),
            }
            for item in files.values()
        ],
        "edges": [item.summary() for item in edges],
        "runtime_includes": sorted(set(runtime_includes)),
    }
    fingerprint = sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return UserMaterialSourceGraph(
        root=root,
        files=tuple(files.values()),
        edges=tuple(edges),
        fingerprint=fingerprint,
        runtime_includes=tuple(sorted(set(runtime_includes))),
        issues=tuple(dict.fromkeys(issues)),
    )


def inspect_abaqus_user_material(
    source: str | Path,
    *,
    kind: str = "auto",
) -> AbaqusUserMaterialInspection:
    """Inventory a Fortran UMAT/UHYPER/VUMAT source without executing it.

    Inspection is deliberately source-only. It neither compiles the routine nor
    claims Abaqus ABI compatibility; that distinction is part of the returned
    machine-readable contract.
    """

    path = Path(source).expanduser().resolve()
    if path.suffix.lower() not in {".f", ".for", ".f90", ".f95", ".f03", ".f08"}:
        raise ValueError(
            "Abaqus user-material inspection requires a Fortran source file."
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    graph = read_user_material_source_graph(path)
    raw = path.read_bytes()
    texts = [
        item.path.read_text(encoding="utf-8", errors="replace") for item in graph.files
    ]
    text = "\n".join(texts)
    upper = text.upper()
    entrypoints = tuple(
        dict.fromkeys(
            re.findall(
                r"(?im)^\s*(?:RECURSIVE\s+)?SUBROUTINE\s+([A-Z][A-Z0-9_]*)\s*\(",
                upper,
            )
        )
    )
    material_entrypoints = tuple(
        item for item in entrypoints if item in {"UMAT", "UHYPER", "VUMAT"}
    )
    selected_kind = str(kind).strip().upper()
    if selected_kind == "AUTO":
        interface = material_entrypoints[0] if len(material_entrypoints) == 1 else None
    elif selected_kind in {"UMAT", "UHYPER", "VUMAT"}:
        interface = selected_kind
    else:
        raise ValueError("kind must be 'auto', 'UMAT', 'UHYPER', or 'VUMAT'.")

    includes = tuple(
        dict.fromkeys(
            match.strip("'\"")
            for match in re.findall(r"(?im)^\s*INCLUDE\s+(['\"][^'\"]+['\"])", text)
        )
    )
    calls = tuple(
        dict.fromkeys(re.findall(r"(?im)\bCALL\s+([A-Z][A-Z0-9_]*)\b", upper))
    )
    utilities = tuple(item for item in calls if item in _ABAQUS_UTILITY_NAMES)
    project_calls = tuple(
        item
        for item in calls
        if item in entrypoints and item not in material_entrypoints
    )
    external = tuple(
        item
        for item in calls
        if item not in _ABAQUS_UTILITY_NAMES
        and item not in material_entrypoints
        and item not in project_calls
    )
    source_symbols = set(re.findall(r"\b[A-Z][A-Z0-9_]*\b", upper))
    missing_contract_symbols = tuple(
        sorted(_REQUIRED_CONTRACT_SYMBOLS.get(interface, set()) - source_symbols)
    )
    findings = []
    if len(material_entrypoints) != 1:
        findings.append(
            UserMaterialInspectionIssue(
                "AFM-USERMAT-SOURCE-001",
                "error",
                "Source inspection requires exactly one UMAT, UHYPER or VUMAT entry point.",
            )
        )
    elif interface not in material_entrypoints:
        findings.append(
            UserMaterialInspectionIssue(
                "AFM-USERMAT-SOURCE-002",
                "error",
                f"Requested {interface} entry point is not present in the source.",
            )
        )
    if utilities:
        findings.append(
            UserMaterialInspectionIssue(
                "AFM-USERMAT-SOURCE-003",
                "error",
                "The routine calls Abaqus utility functions that require explicit "
                "replacement or an Abaqus-compatible support library: "
                + ", ".join(utilities),
            )
        )
    if missing_contract_symbols:
        findings.append(
            UserMaterialInspectionIssue(
                "AFM-USERMAT-SOURCE-004",
                "error",
                "The detected entry point does not expose the minimum symbols "
                "needed by the restricted material-point contract: "
                + ", ".join(missing_contract_symbols),
            )
        )
    if external:
        findings.append(
            UserMaterialInspectionIssue(
                "AFM-USERMAT-SOURCE-101",
                "warning",
                "Unresolved subroutine calls require additional source or an "
                "explicit replacement before compilation: " + ", ".join(external),
            )
        )
    for issue in graph.issues:
        code, _, message = issue.partition(":")
        findings.append(
            UserMaterialInspectionIssue(
                code or "AFM-USERMAT-INCLUDE-000",
                "error",
                message.strip() or issue,
            )
        )
    if interface == "VUMAT":
        route = "restricted_vumat_batch_adapter"
    elif interface == "UHYPER":
        route = "restricted_uhyper_energy_adapter"
    elif interface == "UMAT":
        route = "restricted_umat_material_point_adapter"
    else:
        route = "manual_interface_identification"
    if interface is not None and not findings:
        findings.append(
            UserMaterialInspectionIssue(
                "AFM-USERMAT-SOURCE-100",
                "info",
                "The source is a candidate for adapter development. Compilation, "
                "material-point path comparison, "
                + (
                    "explicit kinematics/stability checks"
                    if interface == "VUMAT"
                    else "tangent checks"
                )
                + ", and global FEM integration remain required before production use.",
            )
        )
    return AbaqusUserMaterialInspection(
        source=str(path),
        source_sha256=sha256(raw).hexdigest(),
        source_graph=graph,
        interface=interface,
        entrypoints=entrypoints,
        includes=includes,
        abaqus_utility_calls=utilities,
        project_calls=project_calls,
        external_calls=external,
        missing_contract_symbols=missing_contract_symbols,
        route=route,
        findings=tuple(findings),
    )
