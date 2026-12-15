# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional columnar transport of the existing finite-strain point contract.

No constitutive equations, state acceptance or framework objects live here.
Providers opting into ``update_array_batch`` avoid constructing one Python
input/output object per point. The scalar and ordered-object protocols remain
available. Optional channels are either defined for the whole batch or absent.
"""

from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np

try:
    from .._hex_native import all_finite as _native_all_finite
except ImportError:
    _native_all_finite = None

try:
    from .._hex_native import _frozen_finite
except ImportError:
    _frozen_finite = None

from .._orientation import positive_finite_determinants

from .user_material import (
    MaterialPointInput,
    MaterialPointOutput,
    MaterialStateSchema,
    MaterialTangentConvention,
    UserMaterial,
    _STATE_NAME,
    _symmetric_tensors,
    _real_material_scalar,
)


def _immutable_payload(value):
    """Return the complete immutable binary64 owner, not a view or pointer."""
    owner = value
    while type(owner) is np.ndarray:
        owner = owner.base
    if (type(owner) is bytes and value.dtype == np.float64
            and value.flags.c_contiguous and value.nbytes == len(owner)):
        return owner
    return None


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _AdmittedGradient:
    """Proof of orientation for one whole immutable batch, not an ndarray view."""

    payload: bytes | None

    def __init__(self, value):
        if not positive_finite_determinants(value).all():
            raise ValueError("Mean deformation gradient must have positive determinant.")
        object.__setattr__(self, "payload", _immutable_payload(value))

    @classmethod
    def _from_native_batch(cls, payload, screen):
        """Paired immutable outputs of the trusted gradient dispatcher only."""
        from .._orientation import _resolve_orientation
        if type(payload) is not bytes or type(screen) is not bytes:
            raise TypeError("Expected immutable gradient and orientation buffers.")
        value = np.frombuffer(payload, dtype=float).reshape(-1, 3, 3)
        if not _resolve_orientation(value, screen).all():
            raise ValueError("Mean deformation gradient must have positive determinant.")
        proof = object.__new__(cls)
        object.__setattr__(proof, "payload", payload)
        return proof

    def matches(self, value):
        return (self.payload is not None and type(value) is np.ndarray
                and value.ndim == 3 and value.shape[1:] == (3, 3)
                and _immutable_payload(value) is self.payload)

    def view(self):
        if self.payload is None:
            raise ValueError("Cannot reuse gradient admission for partial or mutable storage.")
        return np.frombuffer(self.payload, dtype=float).reshape(-1, 3, 3)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _AdmittedHistory:
    """Finiteness of one explicit output, never permission to commit it."""

    payload: bytes | None
    shape: tuple

    def __init__(self, response):
        from ._explicit_material import ExplicitMaterialBatchOutput, _owned_validated_response

        if type(response) is not ExplicitMaterialBatchOutput:
            raise TypeError("History admission requires a checked explicit response.")
        state = _owned_validated_response(response).state_new
        object.__setattr__(self, "payload", _immutable_payload(state))
        object.__setattr__(self, "shape", state.shape)

    def matches(self, value):
        return (self.payload is not None and type(value) is np.ndarray
                and value.shape == self.shape and _immutable_payload(value) is self.payload)

    def view(self, shape):
        if self.payload is None or self.shape != shape:
            raise ValueError(f"state_old must have shape {shape} and complete immutable storage.")
        return np.frombuffer(self.payload, dtype=float).reshape(shape)


def _array(value, shape, label):
    """Immutable payload with independent metadata across validation boundaries."""
    if np.iscomplexobj(value):
        raise ValueError(f"{label} must be real; complex values are not supported.")
    selected = np.asarray(value, dtype=float)
    if selected.shape != shape:
        raise ValueError(f"{label} must be finite with shape {shape}.")
    if selected.size == 0:
        # NumPy may use a different sentinel address for an empty bytes view
        # and its zero-width slice. No data are addressed: pointer subtraction
        # is neither necessary nor a meaningful storage-bound test here.
        return np.frombuffer(b"", dtype=float).reshape(shape)
    owner = selected
    while isinstance(owner, np.ndarray):
        owner = owner.base
    offset = 0
    if isinstance(owner, bytes) and selected.flags.c_contiguous:
        # A contiguous batch may occupy only part of an immutable allocation.
        # Rebuild its metadata over that allocation, not over the caller's
        # mutable ndarray object. Read-only views of writable owners are NOT
        # eligible. Bounds also cover unaligned and empty byte-backed slices.
        offset = (selected.__array_interface__["data"][0]
                  - np.frombuffer(owner, dtype=np.uint8).__array_interface__["data"][0])
        if offset < 0 or offset + selected.nbytes > len(owner):
            raise ValueError(f"{label} has invalid immutable storage bounds.")
    elif _frozen_finite is not None and selected.flags.c_contiguous and selected.size >= 4096:
        # One pass over a live value. Validate the bits copied, not a later
        # read of the provider's potentially mutable array.
        payload = _frozen_finite(selected)
        if payload is None:
            raise ValueError(f"{label} must be finite with shape {shape}.")
        return np.frombuffer(payload, dtype=float).reshape(shape)
    else:
        owner = selected.tobytes(order="C")
    # Freeze mutable inputs before checking: validation describes the detached
    # snapshot, not a live buffer another callback might concurrently change.
    result = np.frombuffer(owner, dtype=float, count=selected.size, offset=offset).reshape(shape)
    finite = (_native_all_finite(result) if _native_all_finite is not None
              else np.isfinite(result).all())
    if not finite:
        raise ValueError(f"{label} must be finite with shape {shape}.")
    # Fresh metadata prevents caller-side shape/dtype edits from propagating.
    return result


def _constant_column(columns, name, scalar, count):
    """One immutable payload per scalar on this kernel; never share array metadata."""
    bits = np.float64(scalar).tobytes()
    data = columns.get(name)
    if type(data) is not bytes or len(data) != count * len(bits) or data[:len(bits)] != bits:
        data = columns[name] = bits * count
    return np.frombuffer(data, dtype=float)


@dataclass(frozen=True)
class MaterialPointArrayBatchInput:
    """Read-only finite-strain arrays sharing one schema, time and parameter set."""
    deformation_gradient_old: np.ndarray
    deformation_gradient_new: np.ndarray
    state_old: np.ndarray
    state_schema: MaterialStateSchema
    time: float
    time_increment: float
    properties: np.ndarray = field(default_factory=lambda: np.empty(0))
    temperature: np.ndarray | None = None
    temperature_increment: np.ndarray | None = None
    field_variables: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.state_schema, MaterialStateSchema):
            raise TypeError("state_schema must be a MaterialStateSchema.")
        current = self.deformation_gradient_new
        values = current.view() if type(current) is _AdmittedGradient else np.asarray(current)
        if values.ndim != 3 or len(values) == 0:
            raise ValueError(
                "An array batch requires at least one deformation gradient."
            )
        count = len(values)
        for name in ("deformation_gradient_old", "deformation_gradient_new"):
            raw = getattr(self, name)
            if type(raw) is _AdmittedGradient:
                value = raw.view()
                if len(value) != count:
                    raise ValueError(f"{name} must have shape ({count}, 3, 3).")
            else:
                value = _array(raw, (count, 3, 3), name)
                if not positive_finite_determinants(value).all():
                    raise ValueError(f"{name} must have positive determinants.")
            object.__setattr__(self, name, value)
        shape = (count, self.state_schema.size)
        state = self.state_old
        history = (state.view(shape) if type(state) is _AdmittedHistory
                   else _array(state, shape, "state_old"))
        object.__setattr__(self, "state_old", history)
        time = _real_material_scalar(self.time, label="time")
        increment = _real_material_scalar(self.time_increment, label="time_increment")
        if increment <= 0:
            raise ValueError("Material time must be finite and increment positive.")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "time_increment", increment)
        if np.iscomplexobj(self.properties):
            raise ValueError("properties must be real; complex values are not supported.")
        properties = np.asarray(self.properties, dtype=float).reshape(-1)
        object.__setattr__(
            self, "properties", _array(properties, properties.shape, "properties")
        )
        for name in ("temperature", "temperature_increment"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _array(value, (count,), name))
        if self.field_variables is not None:
            values = np.asarray(self.field_variables)
            if values.ndim != 2 or len(values) != count:
                raise ValueError("field_variables must have shape (points, fields).")
            object.__setattr__(
                self, "field_variables", _array(values, values.shape, "field_variables")
            )

    @property
    def point_count(self):
        return len(self.deformation_gradient_new)

    def _scalar_point(self,index):
        """Detached ordinary request for a lane that needs the scalar fallback."""
        def at(values):
            return None if values is None else values[index]
        return MaterialPointInput(self.deformation_gradient_old[index],self.deformation_gradient_new[index],
            self.time,self.time_increment,self.properties,self.state_old[index],self.state_schema,
            at(self.temperature),at(self.temperature_increment),at(self.field_variables))


@dataclass(frozen=True)
class MaterialPointArrayBatchOutput:
    """Stress, declared tangent and uncommitted state in matching point order.

    Optional energy channels use the same reference-volume convention as
    MaterialPointOutput. No clipping or thermodynamic approval is implied.
    """
    cauchy_stress: np.ndarray
    consistent_tangent: np.ndarray
    state_new: np.ndarray
    tangent_convention: MaterialTangentConvention
    state_schema: MaterialStateSchema
    strain_energy_density: np.ndarray | None = None
    dissipation_density_increment: np.ndarray | None = None
    suggested_time_scale: np.ndarray | None = None
    stored_energy_density_components: Mapping[str, np.ndarray] = field(
        default_factory=dict
    )

    def __post_init__(self):
        if not isinstance(self.state_schema, MaterialStateSchema):
            raise TypeError("state_schema must be a MaterialStateSchema.")
        if not isinstance(self.tangent_convention, MaterialTangentConvention):
            raise TypeError("tangent_convention must be a MaterialTangentConvention.")
        stress = np.asarray(self.cauchy_stress)
        if stress.ndim != 3:
            raise ValueError("An array response requires a batch of stress tensors.")
        count = len(stress)
        stress = _array(stress, (count, 3, 3), "cauchy_stress")
        if not _symmetric_tensors(stress):
            raise ValueError("cauchy_stress must be symmetric at every point.")
        object.__setattr__(self, "cauchy_stress", stress)
        object.__setattr__(
            self,
            "consistent_tangent",
            _array(
                self.consistent_tangent,
                (count, *self.tangent_convention.array_shape),
                "consistent_tangent",
            ),
        )
        object.__setattr__(
            self,
            "state_new",
            _array(self.state_new, (count, self.state_schema.size), "state_new"),
        )
        for name in ("strain_energy_density", "dissipation_density_increment"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _array(value, (count,), name))
        scales = (
            np.ones(count)
            if self.suggested_time_scale is None
            else self.suggested_time_scale
        )
        scales = _array(scales, (count,), "suggested_time_scale")
        if np.any(scales <= 0):
            raise ValueError("suggested_time_scale must be positive.")
        object.__setattr__(self, "suggested_time_scale", scales)
        components = {}
        for name, value in self.stored_energy_density_components.items():
            key = str(name).strip().upper()
            if not key or not _STATE_NAME.fullmatch(key) or key in components:
                raise ValueError(
                    "Stored-energy component names must be unique result-variable names."
                )
            components[key] = _array(value, (count,), key)
        if components:
            if self.strain_energy_density is None:
                raise ValueError(
                    "Stored-energy components require strain_energy_density."
                )
            energy = self.strain_energy_density
            tolerance = 2e-14 * np.maximum(1.0, np.abs(energy)) + 2e-12 * np.abs(energy)
            if np.any(np.abs(sum(components.values()) - energy) > tolerance):
                raise ValueError(
                    "Stored-energy components must sum to strain_energy_density at every point."
                )
        object.__setattr__(self, "stored_energy_density_components", components)

    @property
    def point_count(self):
        return len(self.cauchy_stress)

    def _scalar_response(self,index):
        """Preserve optional physical channels when one lane needs another trial."""
        def at(values):
            return None if values is None else values[index]
        return MaterialPointOutput(self.cauchy_stress[index],self.consistent_tangent[index],
            self.state_new[index],tangent_convention=self.tangent_convention,state_schema=self.state_schema,
            strain_energy_density=at(self.strain_energy_density),
            suggested_time_scale=self.suggested_time_scale[index],
            dissipation_density_increment=at(self.dissipation_density_increment),
            stored_energy_density_components={k:v[index] for k,v in self.stored_energy_density_components.items()})


def validated_material_array_batch_update(
    material: UserMaterial, request: MaterialPointArrayBatchInput
) -> MaterialPointArrayBatchOutput:
    """Validate one columnar batch; failures never silently fall back."""
    if not isinstance(material, UserMaterial):
        raise TypeError(
            "Array providers must retain the ordinary UserMaterial contract."
        )
    if not isinstance(request, MaterialPointArrayBatchInput):
        raise TypeError("request must be a MaterialPointArrayBatchInput.")
    if request.state_schema != material.state_schema:
        raise ValueError("Array batch state schema does not match the material.")
    # Data buffers are immutable; ndarray metadata (shape/dtype) is not.
    # A provider may reshape its own views without altering the caller's next
    # line-search request or the expected number of returned points.
    result = material.update_array_batch(replace(request))
    if not isinstance(result, MaterialPointArrayBatchOutput):
        raise TypeError("update_array_batch must return MaterialPointArrayBatchOutput.")
    # Revalidate at the boundary even if provider code modified its result.
    result = replace(result)
    if result.point_count != request.point_count:
        raise ValueError("Array batch response count differs from request.")
    if result.state_schema != material.state_schema:
        raise ValueError("Array response changed the material state schema.")
    if result.tangent_convention != material.tangent_convention:
        raise ValueError("Array response changed the material tangent convention.")
    return result
