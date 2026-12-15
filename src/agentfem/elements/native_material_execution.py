# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Trusted compiled material ABI, fused with built-in Hex8 arithmetic.

Provider authors supply a reentrant C function and exact Python fallback.
State width is arbitrary; ABI v1 carries stress, state and internal work only.
No pointers are serialized. Core retains increment checks and state ownership.
"""
import ctypes
import hashlib
from dataclasses import replace
import numpy as np
from .explicit_execution import ExplicitHexBodyKernel, ExplicitHexBodyOutput
from ..constitutive._explicit_material import ExplicitMaterialBatchOutput, ExplicitMaterialCutbackRequest


def _frozen_storage(value):
    """A read-only ndarray alone can still have a writable backing array."""
    while type(value) is np.ndarray:
        value = value.base
    return type(value) is bytes


def native_explicit_hex_kernel(material, function, *, properties, density,
                               identity, fallback, validate=None, workers=1, cell_workers=1,
                               tile_size=None, fuse_viscosity=False):
    """Bind trusted C material code, not a data-file address.

    ABI: void(int n, double* F_old, F_new, state_old, properties,
    double dt, double rho, double* stress, state_new, work, int* status).
    Arrays are contiguous row-major float64. Nonzero status requests repair.
    Every worker is joined before repair and before publishing immutable output.
    function must retain its CDLL owner for the entire kernel lifetime.
    Optional tile_size dynamically distributes independent material points.
    Providers must be invariant to batch partitioning. None retains static slices.
    fuse_viscosity optionally joins the unchanged bulk-viscosity cell arithmetic
    to body execution, with local nodal gather and separate physical outputs.
    It requires the checked damped dispatcher; False preserves ordinary execution.
    """
    return _bind_native_hex(material, function, properties=properties, density=density,
                            identity=identity, fallback=fallback, validate=validate,
                            workers=workers, cell_workers=cell_workers, tile_size=tile_size,
                            fuse_viscosity=fuse_viscosity, direct_stretch=False)


def _bind_native_hex(material, function, *, properties, density, identity, fallback,
                     validate, workers, cell_workers, tile_size, fuse_viscosity, direct_stretch,
                     history_functions=None, close_repair=None, history_bounds=None):
    from .. import _body_pipeline
    from ..constitutive.material_array_batch import _immutable_payload
    if direct_stretch and not hasattr(_body_pipeline, '_run_stretch_checked'):
        raise RuntimeError('Direct stretch requires the matching native body dispatcher')
    if type(fuse_viscosity) is not bool:
        raise TypeError('fuse_viscosity must be boolean')
    if fuse_viscosity and not hasattr(_body_pipeline, 'run_damped_checked'):
        raise RuntimeError('This installed native dispatcher does not support fused viscosity')
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError('Native material workers must be an integer in [1,16]')
    if tile_size is not None:
        if type(tile_size) is not int or not 1 <= tile_size <= 2147483647:
            raise ValueError('Native material tile_size must be a positive 32-bit integer or None')
        if not hasattr(_body_pipeline, 'run_tiled_checked'):
            raise RuntimeError('This installed native dispatcher does not support tiled execution')
    if not isinstance(function, ctypes._CFuncPtr):
        raise TypeError('A trusted ctypes C function is required')
    if not callable(fallback) or (validate is not None and not callable(validate)):
        raise TypeError('Material fallback and validator must be callable')
    if not np.isfinite(density) or density <= 0:
        raise ValueError('Positive finite density required')
    if np.iscomplexobj(properties):
        raise ValueError('Real properties required')
    parameters = np.asarray(properties, dtype=float)
    if parameters.ndim != 1 or not np.isfinite(parameters).all():
        raise ValueError('Finite one-dimensional properties required')
    parameters = np.frombuffer(parameters.tobytes(), dtype=float)
    width = material.state_schema.size
    if width < 1:
        raise ValueError('Native material ABI requires a nonempty state schema')
    address = ctypes.cast(function, ctypes.c_void_p).value
    paired = (history_functions is not None and not direct_stretch and tile_size is not None
              and 2 <= tile_size <= 1024 and 7 <= width <= 70
              and hasattr(_body_pipeline, '_run_paired_history_checked'))
    if paired:
        from ..constitutive.compiled_corotational import _MATRICES_PER_LANE
        if (len(history_functions) != 2
                or not all(isinstance(fn, ctypes._CFuncPtr) for fn in history_functions)):
            raise TypeError("Two trusted strain-history functions required")
        address, update = (ctypes.cast(fn, ctypes.c_void_p).value for fn in history_functions)
    cache_stretch = paired or direct_stretch
    from .body_auxiliary import validate_cell_workers
    validate_cell_workers(cell_workers)
    executor = (_body_pipeline.create_pool(max(workers, cell_workers))
                if max(workers, cell_workers) > 1 else None)

    # A single derived value of F, never a constitutive state or a trial
    # decision. A retried/rolled-back step can miss but cannot get stale U.
    stretch_cache = (None, None, 0)

    def close():
        nonlocal stretch_cache
        try:
            if executor is not None:
                executor.close()
        finally:
            stretch_cache = (None, None, 0)
            if close_repair is not None:
                close_repair()

    def evaluate(selected, request, geometry, displacement, _damping=None, *, _counts=None):
        nonlocal stretch_cache
        # Capturing function pins the executable, not just its numerical address.
        if function is None or selected is not material or request.state_schema != material.state_schema:
            raise ValueError('Native binding and material schema/owner differ')
        repair_count = 0

        def repair(index_bytes):
            nonlocal repair_count
            ids = np.frombuffer(index_bytes, dtype=np.int64)
            repair_count = len(ids)
            part = replace(request, deformation_gradient_old=request.deformation_gradient_old[ids],
                deformation_gradient_new=request.deformation_gradient_new[ids], state_old=request.state_old[ids])
            response = fallback(part)
            if not isinstance(response, ExplicitMaterialBatchOutput) or response.state_schema != request.state_schema:
                raise ValueError('Native material repair returned incompatible schema')
            if np.any(response.requested_time_scale < 1):
                raise ExplicitMaterialCutbackRequest('Native repair requests a smaller increment')
            if response.stored_energy_density is not None or response.dissipation_density_increment is not None:
                raise ValueError('Native material ABI v1 does not carry optional energy channels')
            return response.cauchy_stress, response.state_new, response.internal_work_density_increment
        if any(getattr(request, name) is not None for name in
               ('temperature', 'temperature_increment', 'field_variables')):
            raise ValueError('Native material ABI v1 does not carry extra fields')
        checked = hasattr(_body_pipeline, 'run_checked')
        execute = (_body_pipeline.run_nodal_damped_checked if _damping is not None and displacement.ndim == 2 else
                   _body_pipeline.run_damped_checked if _damping is not None else
                   _body_pipeline.run_tiled_checked if tile_size is not None else
                   _body_pipeline.run_checked if checked else _body_pipeline.run)
        extra = ((tile_size or 0, _damping) if _damping is not None else
                 (tile_size,) if tile_size is not None else ())
        inputs = (request.deformation_gradient_old, request.deformation_gradient_new,
                  request.state_old, parameters, displacement, geometry.average_gradient,
                  geometry.hourglass_modes, geometry.volume, geometry.hourglass_coefficient)
        screen = None
        staged = False
        if cache_stretch:
            owner, saved, previous_repairs = stretch_cache
            old = _immutable_payload(request.deformation_gradient_old)
            prior = saved if old is not None and old is owner else None
            extra = (tile_size or 0, _damping, prior)
            if paired and history_functions is not None:  # pin both functions in this closure
                execute = _body_pipeline._run_paired_history_checked
                # Only overlap substantial spectral work on a continuing batch.
                # This hint never chooses which points need exact repair.
                if (prior is not None and workers > 1 and request.point_count >= 8192
                        and previous_repairs >= 2 * _MATRICES_PER_LANE
                        and all(map(_frozen_storage, inputs))
                        and all(map(_frozen_storage, _damping or ()))):
                    candidate = getattr(_body_pipeline, '_run_staged_history_checked', None)
                    if candidate is not None:
                        execute = candidate
                        staged = True
                extra += (update,)
                if (history_bounds is not None and request.point_count >= 8192
                        and getattr(_body_pipeline, "_TILED_STATE_BOUNDS", False)):
                    screen = history_bounds()
                    if screen is not None:
                        extra += (ctypes.cast(screen, ctypes.c_void_p).value,)
            else:
                execute = _body_pipeline._run_stretch_checked
        raw = execute(address, inputs, request.time_increment, density, workers, width,
                      len(parameters), repair, executor, *extra)
        n = request.point_count
        if checked:
            from ._checked_body_transport import checked_body_transport
            output = checked_body_transport(raw[:6], request.state_schema, n, columns)
            if screen is not None:
                validate(output.material_response, screened=raw[1])
            elif validate is not None:
                validate(output.material_response)
            if cache_stretch:
                key = _immutable_payload(request.deformation_gradient_new)
                stretch_cache = (key, raw[-1], repair_count) if key is not None else (None, None, 0)
                raw = raw[:-1]
        else:
            shapes = ((n,3,3), (n,width), (n,), (n,3,3), (n,8,3), (n,))
            stress, state, work, piola, force, energy = (
                np.frombuffer(value, dtype=float).reshape(shape)
                for value, shape in zip(raw, shapes, strict=True))
            response = ExplicitMaterialBatchOutput(stress, state, request.state_schema, work)
            if validate is not None:
                validate(response)
            output = ExplicitHexBodyOutput(response, piola, force, energy)
        if _counts is not None:
            _counts["native_material_batches"] += 1
            _counts["material_dispatched_points"] += n
            if repair_count:
                _counts["material_repaired_points"] += repair_count
            if paired:
                _counts["staged_history_batches" if staged else "paired_history_batches"] += 1
            if screen is not None:
                _counts["tiled_state_bounds_batches"] += 1
        return (output, raw[6:]) if _damping is not None else output

    def damped(selected, request, geometry, displacement, velocity, coefficients, *,
               _increment=None, _counts=None):
        from ._bulk_viscosity import BulkViscosityResponse, _bulk_viscosity_from_checked_gradient
        payload = (velocity, geometry.cell_nodes, geometry.lumped_mass,
                   *(coefficients[name] for name in
                     ('density', 'wave_speed', 'characteristic_length', 'linear', 'quadratic')))
        if _increment is not None:
            payload += (_increment,)
        body, raw = evaluate(selected, request, geometry, displacement, payload, _counts=_counts)
        fallback_used = np.any(np.frombuffer(raw[-1], dtype=np.int32))
        if fallback_used:
            # Preserve the established conditioning fallback, without repeating
            # material evaluation or publishing partially valid damping.
            viscosity = _bulk_viscosity_from_checked_gradient(
                geometry, request.deformation_gradient_new,
                velocity[geometry.cell_nodes], **coefficients)
        elif _increment is not None:
            from ._bulk_viscosity import _AssembledDamping, _finish_cell_work
            stride = _body_pipeline._DAMPED_WORK_BLOCK
            if raw[0] is not None or any(len(value) != 8 * request.point_count for value in raw[1:5]):
                raise ValueError("Invalid assembled damping output.")
            power, signed, absolute, bound = (np.frombuffer(value, float) for value in raw[1:5])
            viscosity = _AssembledDamping(power, bound, _finish_cell_work(
                signed[::stride], absolute[::stride]))
        else:
            n = request.point_count
            viscosity = BulkViscosityResponse(*(
                np.frombuffer(value, dtype=float).reshape(shape)
                for value, shape in zip(raw[:-1], ((n,8,3), (n,), (n,), (n,), (n,)), strict=True)))
            # Only the checked dispatcher guarantees finite force, pressure
            # and rate as well as nonnegative power and damping bound.
            from .explicit_execution import _array_stamp, _VISCOSITY_FIELDS
            object.__setattr__(viscosity, '_transport_stamp',
                               _array_stamp(viscosity, n, _VISCOSITY_FIELDS))
        if _counts is not None:
            _counts["damping_fallback_batches" if fallback_used else "damping_native_batches"] += 1
        return body, viscosity

    from .body_auxiliary import auxiliary_callbacks, gather_callback
    kinematics, viscosity = auxiliary_callbacks(workers=cell_workers, executor=executor)
    execution_identity = {
        'provider': 'agentfem.native_material_hex', 'abi': 1, 'revision': 6,
        **({'stretch_integral': 'direct_log_guarded.v1'} if direct_stretch else {}),
        **({'history_scheduling': 'paired_binary64.v1'} if paired else {}),
        'worker_validation': hasattr(_body_pipeline, 'run_checked'),
        'worker_lifecycle': 'instance_sleeping_joined_batches',
        'fused_affine_screen': True,
        'material': identity, 'state_width': width, 'property_count': len(parameters),
        **({'viscosity_scheduling': 'body_cell_fused'} if fuse_viscosity else {}),
        **({'material_scheduling': 'dynamic_tiles', 'tile_size': tile_size} if tile_size is not None else {}),
        'workers': workers, 'cell_workers': cell_workers, 'state_owner': 'core', 'density': float(density),
        'properties_sha256': hashlib.sha256(parameters.tobytes()).hexdigest()}
    # ABI v1 requires independent points and partition-invariant providers.
    # Preserve code/law/properties/precision identity; only scheduling may vary.
    restart_identity = {key: value for key, value in execution_identity.items()
                        if key not in {'workers', 'cell_workers', 'material_scheduling', 'tile_size',
                                       'viscosity_scheduling', 'history_scheduling'}}
    restart_identity['scheduling_contract'] = 'independent_points.v1'
    kernel = ExplicitHexBodyKernel(evaluate, execution_identity,
        prepare_kinematics=kinematics, evaluate_viscosity=viscosity,
        gather_cell_vectors=gather_callback(workers=cell_workers, executor=executor),
        release_resources=close if cache_stretch or executor is not None or close_repair is not None else None,
        restart_identity=restart_identity, evaluate_damped=damped if fuse_viscosity else None,
        nodal_damping=fuse_viscosity and hasattr(_body_pipeline, 'run_nodal_damped_checked'))
    columns = kernel._scalar_columns
    if hasattr(executor, "cell_work"):
        object.__setattr__(kernel, "_work_executor", executor)
    object.__setattr__(kernel, "_native_body", evaluate)
    if fuse_viscosity:
        object.__setattr__(kernel, "_native_damped", damped)
    if (kernel.nodal_damping and kernel._work_executor is not None
            and hasattr(_body_pipeline, '_DAMPED_WORK_BLOCK')):
        # A replacement callback must keep the public separate-force contract.
        object.__setattr__(kernel, '_assembled_damped', damped)
    return kernel
