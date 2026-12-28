# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Instance-local trusted execution boundary for response-only Hex8 arithmetic.

Kernels return detached arrays. They do not receive quadrature Fields, PETSc
objects or a commit operation. This is an execution extension, not a new law,
an automatic stability certificate, or isolation from malicious Python code.
"""
from dataclasses import dataclass, field
import json
from typing import Callable, Mapping

import numpy as np

from ..constitutive._explicit_material import ExplicitMaterialBatchOutput
from ..constitutive.material_array_batch import _AdmittedGradient, _AdmittedHistory, _array, _constant_column


@dataclass(frozen=True)
class ExplicitHexGeometry:
    average_gradient: np.ndarray
    hourglass_modes: np.ndarray
    volume: np.ndarray
    hourglass_coefficient: np.ndarray
    coordinates: np.ndarray | None = None
    reference_perturbation_radius: np.ndarray | None = None
    lumped_mass: np.ndarray | None = None
    cell_nodes: np.ndarray | None = None
    _maximum_cell_node: int = field(default=-1, init=False, repr=False)

    def __post_init__(self):
        n = len(self.volume)
        for name, shape in (("average_gradient", (n, 8, 3)),
                            ("hourglass_modes", (n, 8, 4)),
                            ("volume", (n,)), ("hourglass_coefficient", (n,))):
            object.__setattr__(self, name, _array(getattr(self, name), shape, name))
        if np.any(self.volume <= 0) or np.any(self.hourglass_coefficient < 0):
            raise ValueError("Invalid explicit Hex8 reference geometry")
        if (self.coordinates is None) != (self.reference_perturbation_radius is None):
            raise ValueError("Kinematic geometry requires coordinates and perturbation radii")
        if self.coordinates is not None:
            object.__setattr__(self, 'coordinates', _array(self.coordinates, (n,8,3), 'coordinates'))
            object.__setattr__(self, 'reference_perturbation_radius', _array(
                self.reference_perturbation_radius, (n,), 'reference_perturbation_radius'))
            if np.any(self.reference_perturbation_radius < 0):
                raise ValueError("Negative reference perturbation radius")
        if self.lumped_mass is not None:
            object.__setattr__(self, 'lumped_mass', _array(self.lumped_mass, (n,8), 'lumped_mass'))
            if np.any(self.lumped_mass <= 0):
                raise ValueError("Positive physical lumped masses required")
        if self.cell_nodes is not None:
            from .._resident_field_records import _freeze
            nodes = np.asarray(self.cell_nodes)
            if (nodes.shape != (n, 8) or nodes.dtype.kind not in 'iu'
                    or np.any(nodes < 0) or np.any(nodes > np.iinfo(np.int32).max)):
                raise ValueError("Explicit Hex8 node map requires nonnegative int32-sized indices")
            object.__setattr__(self, 'cell_nodes', _freeze(nodes.astype(np.int32, copy=False)))
            object.__setattr__(self, '_maximum_cell_node', int(self.cell_nodes.max(initial=-1)))


@dataclass(frozen=True)
class ExplicitHexBodyOutput:
    material_response: ExplicitMaterialBatchOutput
    first_piola_stress: np.ndarray
    internal_force: np.ndarray
    hourglass_energy: np.ndarray

    def __post_init__(self):
        if not isinstance(self.material_response, ExplicitMaterialBatchOutput):
            raise TypeError("Expected ExplicitMaterialBatchOutput")
        n = self.material_response.point_count
        for name, shape in (("first_piola_stress", (n, 3, 3)),
                            ("internal_force", (n, 8, 3)), ("hourglass_energy", (n,))):
            object.__setattr__(self, name, _array(getattr(self, name), shape, name))
        if np.any(self.hourglass_energy < 0):
            raise ValueError("Hourglass stabilization energy must be nonnegative")
        object.__setattr__(self, '_transport_stamp', _body_transport_stamp(self))


def _body_transport_stamp(output):
    return _array_stamp(output, output.material_response.point_count,
                        ('first_piola_stress', 'internal_force', 'hourglass_energy'))


def _array_stamp(output, count, names):
    records = []
    for name in names:
        value = getattr(output, name)
        owner = value
        while isinstance(owner, np.ndarray):
            owner = owner.base
        records.append((name, value, owner, value.shape, value.strides,
                        value.dtype.str, value.ctypes.data))
    return count, tuple(records)


def _detached_arrays(output, expected, count):
    """Reuse only exact immutable buffers; never share mutable view metadata."""
    stamp = getattr(output, '_transport_stamp', None)
    if type(output) is not expected or stamp is None or stamp[0] != count:
        return None
    result = {}
    for name, original, owner, shape, strides, dtype, pointer in stamp[1]:
        value = getattr(output, name)
        if (value is not original or type(owner) is not bytes or value.flags.writeable
                or value.shape != shape or value.strides != strides
                or value.dtype.str != dtype or value.ctypes.data != pointer):
            return None
        offset = pointer - np.frombuffer(owner, dtype=np.uint8).ctypes.data
        result[name] = np.frombuffer(owner, dtype=float, count=value.size, offset=offset).reshape(shape)
    return result


def _owned_body_output(output, response):
    arrays = _detached_arrays(output, ExplicitHexBodyOutput, response.point_count)
    if arrays is not None:
        result = object.__new__(ExplicitHexBodyOutput)
        object.__setattr__(result, 'material_response', response)
        for name, value in arrays.items():
            object.__setattr__(result, name, value)
        return result
    return ExplicitHexBodyOutput(response, output.first_piola_stress,
                                 output.internal_force, output.hourglass_energy)


@dataclass(frozen=True)
class ExplicitHexBodyKernel:
    """Trusted callback: ``evaluate(material, request, geometry, displacement)``.

    The output includes material response, work-conjugate Piola stress, total
    cell internal force (material plus hourglass), and hourglass energy. The
    callback must preserve the material's declared law and exact fallback rules.
    Identify its pinned implementation in ``identity``. Core checks transport
    and acceptance; scientific equivalence needs separate reference tests.
    Optional ``restart_identity`` declares invariant scientific/state semantics
    across operational configurations; omitting it retains exact identity.
    """
    evaluate: Callable
    identity: Mapping
    prepare_kinematics: Callable | None = None
    evaluate_viscosity: Callable | None = None
    gather_cell_vectors: Callable | None = None
    release_resources: Callable | None = field(default=None, repr=False, compare=False)
    restart_identity: Mapping | None = None
    evaluate_damped: Callable | None = None
    # Both callbacks may consume a frozen (nodes, 3) displacement with
    # geometry.cell_nodes. Ordinary/custom cell providers stay unchanged.
    nodal_damping: bool = field(default=False, kw_only=True)
    _work_executor: object = field(default=None, init=False, repr=False, compare=False)
    _scalar_columns: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _identity_json: str = field(init=False, repr=False)
    _restart_identity_json: str | None = field(init=False, repr=False)

    def __post_init__(self):
        if not callable(self.evaluate) or not isinstance(self.identity, Mapping):
            raise TypeError("Kernel requires a callback and identity mapping")
        encoded = json.dumps(dict(self.identity), sort_keys=True, allow_nan=False)
        if not self.identity:
            raise ValueError("Kernel requires a nonempty pinned identity")
        object.__setattr__(self, "_identity_json", encoded)
        if self.restart_identity is not None and (
            not isinstance(self.restart_identity, Mapping) or not self.restart_identity
        ):
            raise TypeError("restart_identity must be a nonempty compatibility mapping or None")
        object.__setattr__(self, "_restart_identity_json", None if self.restart_identity is None
                           else json.dumps(dict(self.restart_identity), sort_keys=True, allow_nan=False))
        if self.prepare_kinematics is not None and not callable(self.prepare_kinematics):
            raise TypeError("prepare_kinematics must be callable or None")
        if self.evaluate_viscosity is not None and not callable(self.evaluate_viscosity):
            raise TypeError("evaluate_viscosity must be callable or None")
        if self.gather_cell_vectors is not None and not callable(self.gather_cell_vectors):
            raise TypeError("gather_cell_vectors must be callable or None")
        if self.release_resources is not None and not callable(self.release_resources):
            raise TypeError("release_resources must be callable or None")
        if self.evaluate_damped is not None and not callable(self.evaluate_damped):
            raise TypeError("evaluate_damped must be callable or None")
        if type(self.nodal_damping) is not bool or (
                self.nodal_damping and (self.prepare_kinematics is None or self.evaluate_damped is None)):
            raise TypeError("Nodal damping requires kinematic and damped callbacks")

    def close(self):
        """Release instance execution resources, never solver state."""
        self._scalar_columns.clear()
        if self.release_resources is not None:
            self.release_resources()

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def summary(self):
        return {"kind": "trusted_explicit_hex_body_kernel", "identity": json.loads(self._identity_json),
                "state_owner": "core", "scope": "serial_response_only_hex8",
                "kinematic_screen": self.prepare_kinematics is not None,
                "bulk_viscosity": self.evaluate_viscosity is not None,
                "cell_gather": self.gather_cell_vectors is not None}

    def checkpoint_summary(self):
        """Explicit provider compatibility, never inferred from a backend name.

        A declaration may omit operational settings only when those settings
        preserve the law, discrete update and state encoding. The original
        summary retains actual execution provenance. Without a declaration,
        legacy exact-identity behavior remains unchanged.
        """
        if self._restart_identity_json is None:
            return None
        return {**self.summary(), "identity": json.loads(self._restart_identity_json),
                "restart_contract": "agentfem.hex-kernel-restart.v1"}


def _viscosity_coefficients(options, n, columns, *, executor=None, jacobian=None):
    from types import MappingProxyType
    coefficients = {}
    if jacobian is not None:
        from ._bulk_viscosity_policy import BulkViscosityPolicy
        policy = options
        batch = getattr(executor, "_bulk_columns", None)
        # Keep the NumPy error policy, scalar precision and user-defined
        # viscosity options intact on the ordinary path.
        native = None
        if (type(policy) is BulkViscosityPolicy and batch is not None and n >= 8192
                and type(jacobian) is np.ndarray
                and jacobian.shape == (n,) and jacobian.dtype == np.float64
                and jacobian.flags.c_contiguous and jacobian.flags.aligned
                and all(type(v) in (float, np.float64) for v in
                        (policy.reference_density, policy.reference_length))
                and np.geterr()["under"] == "ignore"):
            native = batch(jacobian, policy.reference_density, policy.reference_length)
        if native is None:
            options = policy.options(jacobian)
        else:
            coefficients = {name: np.frombuffer(data, float, count=n)
                            for name, data in zip(("density", "characteristic_length"), native, strict=True)}
            options = {name: getattr(policy, name) for name in ("wave_speed", "linear", "quadratic")}
    for name in ('density', 'wave_speed', 'characteristic_length', 'linear', 'quadratic'):
        if name in coefficients:
            continue
        raw = np.asarray(options[name])
        if raw.shape not in ((), (n,)):
            raise ValueError("Bulk coefficients require scalar or cellwise values")
        values = _array(raw, raw.shape, name)
        if np.any(values < 0 if name in ('linear', 'quadratic') else values <= 0):
            raise ValueError("Invalid bulk viscosity coefficient sign")
        if raw.ndim == 0:
            values = _constant_column(columns, name, values[()], n)
        coefficients[name] = values
    return MappingProxyType(coefficients)


_VISCOSITY_FIELDS = ('internal_force', 'artificial_power', 'volumetric_rate',
                     'isotropic_stress', 'mass_scaled_damping_bound')


def _validated_kernel_viscosity(response, n):
    from ._bulk_viscosity import BulkViscosityResponse
    if not isinstance(response, BulkViscosityResponse) or response.damping_row_majorant is not None:
        raise TypeError("Bulk kernel requires the bounded BulkViscosityResponse contract")
    arrays = _detached_arrays(response, BulkViscosityResponse, n)
    if arrays is not None:
        return BulkViscosityResponse(**arrays)
    result = BulkViscosityResponse(*(_array(getattr(response, name), shape, name)
        for name,shape in (('internal_force',(n,8,3)), ('artificial_power',(n,)),
                           ('volumetric_rate',(n,)), ('isotropic_stress',(n,)),
                           ('mass_scaled_damping_bound',(n,)))))
    if np.any(result.artificial_power < 0) or np.any(result.mass_scaled_damping_bound < 0):
        raise ValueError("Artificial damping power and bound must be nonnegative")
    return result


def prepare_kernel_viscosity(kernel, geometry, gradient, velocity, options, reference):
    n = len(geometry.volume)
    coefficients = _viscosity_coefficients(options, n, kernel._scalar_columns)
    f = _array(gradient, (n,3,3), 'admitted_gradient')
    v = _array(velocity, (n,8,3), 'cell_velocity')
    response = kernel.evaluate_viscosity(geometry, f, v, coefficients, reference)
    return _validated_kernel_viscosity(response, n)


def _call_body(kernel, owner, callback, *args, **kwargs):
    # A kernel can serve several Steps. Bind evidence to this call only;
    # neither a replacement callback nor a custom provider receives the ledger.
    if (callback is getattr(kernel, "_native_body", None)
            or callback is getattr(kernel, "_native_damped", None)):
        kwargs["_counts"] = getattr(getattr(owner, "performance", None), "dispatch_counts", None)
    return callback(*args, **kwargs)


def prepare_kernel_damped_response(kernel, geometry, owner, material, displacement, gradient,
                                   *, nodal_velocity, options, deformation_gradient_old,
                                   time, time_increment, _increment=None, jacobian=None):
    """One detached execution, two physical contributions, one state transaction.

    The optional callback receives immutable nodal velocity and named damping
    coefficients. No solver fields, state owner or automatic step policy cross
    the boundary. The material contract and damping checks remain unchanged.
    """
    n = len(geometry.volume)
    raw = np.asarray(nodal_velocity)
    if (raw.ndim != 2 or raw.shape[1:] != (3,) or geometry.cell_nodes is None
            or geometry.lumped_mass is None or geometry._maximum_cell_node >= len(raw)):
        raise ValueError("Damped execution requires a complete nodal velocity and prepared Hex8 layout")
    velocity = _array(raw, raw.shape, 'nodal_velocity')
    coefficients = _viscosity_coefficients(
        options, n, kernel._scalar_columns, executor=getattr(kernel, "_work_executor", None),
        jacobian=jacobian)
    damping = []

    combined = (_increment is not None and n >= 8192 and kernel.nodal_damping
                and getattr(kernel, '_assembled_damped', None) is kernel.evaluate_damped)
    if combined:
        from .native_material_execution import _frozen_storage
        from ._bulk_viscosity import _AssembledDamping
        combined = (_increment.shape == velocity.shape and _increment.dtype == np.float64
                    and _increment.flags.c_contiguous and _increment.flags.aligned
                    and _frozen_storage(_increment))

    def evaluate(selected, checked, layout, u):
        args = selected, checked, layout, u, velocity, coefficients
        result = _call_body(kernel, owner, kernel.evaluate_damped, *args,
                            **({"_increment": _increment} if combined else {}))
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("Damped kernel must return body and viscosity responses separately")
        body, viscous = result
        damping.append(viscous if combined and type(viscous) is _AssembledDamping
                       else _validated_kernel_viscosity(viscous, n))
        return body

    prepared, element = prepare_kernel_response(kernel, geometry, owner, material, displacement, gradient,
        deformation_gradient_old=deformation_gradient_old, time=time, time_increment=time_increment,
        _evaluate=evaluate)
    return prepared, element, damping[0]


def prepare_kernel_kinematics(kernel, geometry, displacement, *, _owner=None, _with_jacobian=False):
    """Optional fused gradient/reference-ball screen with unchanged fallbacks.

The trusted callback returns F and a boolean mask certifying the core's
reference-ball, orientation-preserving affine-remainder or positive edge-triple
condition. A positive mean determinant alone cannot certify a cell. Uncertified cells
retain affine/Bernstein checks; every mean F still needs positive determinant.
"""
    from ._hex_validity import admits_affine_perturbation, require_positive_hex_jacobian
    nodal = kernel.nodal_damping and np.ndim(displacement) == 2
    if nodal and (geometry.cell_nodes is None or len(displacement) <= geometry._maximum_cell_node):
        raise ValueError("Incomplete nodal displacement")
    n = len(geometry.volume)
    u = _array(displacement, (len(displacement), 3) if nodal else geometry.coordinates.shape,
               'nodal_displacement' if nodal else 'cell_displacement')
    joined = getattr(kernel.prepare_kinematics, "_with_jacobian", None)
    certified = getattr(kernel.prepare_kinematics, "_with_margin", None)
    if (_with_jacobian and certified is not None and nodal and _owner is not None
            and type(geometry) is ExplicitHexGeometry and n >= 8192):
        result, jacobian = certified(geometry, u, owner=_owner)
    elif _with_jacobian and joined is not None:
        result, jacobian = joined(geometry, u)
    else:
        result, jacobian = kernel.prepare_kinematics(geometry, u), None
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise TypeError("Kinematic kernel must return gradient and certified mask")
    proof = result[0] if type(result[0]) is _AdmittedGradient else None
    f = proof.view() if proof is not None else _array(result[0], (n,3,3), 'deformation_gradient')
    if f.shape != (n,3,3):
        raise ValueError("Expected one mean deformation gradient per cell.")
    admitted = np.asarray(result[1])
    if admitted.dtype.kind != 'b' or admitted.shape != (n,):
        raise ValueError("Kinematic kernel needs one boolean reference certificate per cell")
    admitted = admitted.copy()
    pending = ~admitted
    if np.any(pending):
        # Avoid full-mesh advanced-index copies before the cell-local screen.
        indices = np.flatnonzero(pending)
        for start in range(0, len(indices), 2048):
            selected = indices[start:start + 2048]
            local = u[geometry.cell_nodes[selected]] if nodal else u[selected]
            admitted[selected] = admits_affine_perturbation(geometry.coordinates[selected],
                local, f[selected], geometry.reference_perturbation_radius[selected])
    if np.any(~admitted):
        local = u[geometry.cell_nodes[~admitted]] if nodal else u[~admitted]
        require_positive_hex_jacobian(geometry.coordinates[~admitted]+local)
    if proof is None:
        proof = _AdmittedGradient(f)
    if _owner is not None:
        _owner._gradient_proof = proof
    return (f, jacobian) if _with_jacobian else f


def prepare_kernel_response(kernel, geometry, owner, material, displacement, gradient,
                            *, deformation_gradient_old, time, time_increment, _evaluate=None):
    from ..constitutive.material_array_batch import MaterialPointArrayBatchInput
    from ..constitutive._explicit_material import validated_explicit_material_update
    from ..constitutive._explicit_material_driver import ExplicitQuadratureTrial
    from ._finite_uniform_hex import FiniteUniformHexResponse

    # Cache a proof, never a decision to accept a trial. A rejected step,
    # retry or checkpoint restore can cost another check, not stale history.
    current = getattr(owner, "_gradient_proof", None)
    previous = getattr(owner, "_last_gradient_proof", None)
    if type(current) is _AdmittedGradient and current.matches(gradient):
        gradient = current
        owner._last_gradient_proof = current
    if type(previous) is _AdmittedGradient and previous.matches(deformation_gradient_old):
        deformation_gradient_old = previous
    history = owner.response.committed_history()
    proof = getattr(owner, "_history_proof", None)
    if type(proof) is _AdmittedHistory and proof.matches(history):
        history = proof
    request = MaterialPointArrayBatchInput(deformation_gradient_old, gradient,
        history, material.state_schema, time, time_increment)
    if _evaluate is not None and kernel.nodal_damping and np.ndim(displacement) == 2:
        u = _array(displacement, (len(displacement), 3), "nodal_displacement")
    else:
        u = _array(displacement, (request.point_count, 8, 3), "cell_displacement")
    outputs = []

    def evaluate(checked):
        callback = kernel.evaluate if _evaluate is None else _evaluate
        output = _call_body(kernel, owner, callback, material, checked, geometry, u)
        if not isinstance(output, ExplicitHexBodyOutput):
            raise TypeError("Body kernel must return ExplicitHexBodyOutput")
        outputs.append(output)
        return output.material_response

    response = validated_explicit_material_update(material, request, response_evaluator=evaluate)
    if np.any(response.requested_time_scale < 1):
        from ..constitutive._explicit_material import ExplicitMaterialCutbackRequest
        raise ExplicitMaterialCutbackRequest("Material requested a smaller increment; trial rejected without state mutation.")
    output = outputs[0]
    # Repeat transport validation at the execution boundary, including mutated
    # NumPy shape metadata, without copying immutable byte-backed payloads.
    output = _owned_body_output(output, response)
    if (getattr(owner.response, "_owned", None) is not None
            and type(response) is ExplicitMaterialBatchOutput):
        owner._history_proof = _AdmittedHistory(response)
    energy = None if response.stored_energy_density is None else response.stored_energy_density * geometry.volume
    return ExplicitQuadratureTrial(response, output.first_piola_stress), FiniteUniformHexResponse(
        output.internal_force, energy, output.hourglass_energy)
