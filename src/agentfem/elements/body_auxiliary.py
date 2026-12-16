# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateless disjoint-cell adapters; publication follows a complete worker join."""
import numpy as np


def validate_cell_workers(workers):
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError('Cell workers must be an integer in [1,16]')
    return workers


def auxiliary_callbacks(*, workers=1, executor=None):
    from .. import _body_pipeline
    from ._hex_validity import _coordinate_edges
    from ._bulk_viscosity import BulkViscosityResponse
    validate_cell_workers(workers)
    edges = np.ascontiguousarray(_coordinate_edges(), dtype=np.int32)

    def checked(value, shape):
        a = np.asarray(value)
        # The execution boundary has already frozen and finite-checked these
        # arrays. Recheck layout, not every value for a second time per step.
        if a.shape != shape or np.iscomplexobj(a):
            raise ValueError('Native auxiliary array shape contract violated')
        return np.require(a, dtype=float, requirements=('C','A'))

    def kinematics(geometry, displacement, *, operation=0, owner=None):
        n = len(geometry.volume)
        nodal = displacement.ndim == 2
        shape = (len(displacement),3) if nodal else (n,8,3)
        prior = ()
        if owner is not None:
            from ..constitutive.material_array_batch import _immutable_payload
            payload = _immutable_payload(displacement)
            anchor = getattr(owner, "_hex_anchor", None)
            if payload is None or any(_immutable_payload(field) is None for field in (
                    geometry.coordinates, geometry.average_gradient,
                    geometry.reference_perturbation_radius)):
                # A valid view may cover only part of an immutable allocation.
                # Do not retain its larger parent or compare it at offset zero.
                owner._hex_anchor = None
                owner, operation = None, _body_pipeline._GRADIENT_WITH_J
            elif anchor is not None and anchor[0] is geometry and len(anchor[1]) == len(payload):
                prior = (np.frombuffer(anchor[1]), np.frombuffer(anchor[2]))
        raw = _body_pipeline.auxiliary(operation, (
            checked(geometry.coordinates,(n,8,3)), checked(displacement,shape),
            checked(geometry.average_gradient,(n,8,3)),
            checked(geometry.reference_perturbation_radius,(n,)), edges,
            *((geometry.cell_nodes,) if nodal else ()), *prior), workers, executor)
        f = np.frombuffer(raw[0], dtype=float).reshape(n,3,3)
        status = np.frombuffer(raw[1], dtype=np.int32)
        admitted = status.astype(bool)
        if operation:
            from .._small_matrix import _resolve_determinants
            jacobian = _resolve_determinants(f, *raw[2:4], copy=False)
            if owner is not None:
                # Margin belongs to the measured geometry, not accepted state.
                # A retry can reuse it only after testing its actual motion.
                if not prior:
                    owner._hex_anchor = (geometry, payload, raw[4])
                elif 2 * np.count_nonzero(status == 2) < n:
                    owner._hex_anchor = None  # rebuild when most cells missed
                # Older binaries returned only F, cell mask, J, J mask and
                # (on an anchor build) margin. Never guess their orientation.
                if len(raw) == (5 if prior else 6):
                    from ..constitutive.material_array_batch import _AdmittedGradient
                    f = _AdmittedGradient._from_native_batch(raw[0], raw[-1])
            return (f, admitted), jacobian
        return f, admitted

    if hasattr(_body_pipeline, "_GRADIENT_WITH_J"):
        from functools import partial
        kinematics._with_jacobian = partial(
            kinematics, operation=_body_pipeline._GRADIENT_WITH_J)
        if hasattr(_body_pipeline, "_GRADIENT_WITH_MARGIN"):
            kinematics._with_margin = partial(
                kinematics, operation=_body_pipeline._GRADIENT_WITH_MARGIN)

    def viscosity(geometry, f, velocity, coefficients, reference):
        n = len(geometry.volume)
        if geometry.lumped_mass is None:
            return reference()
        raw = _body_pipeline.auxiliary(1, (
            checked(f,(n,3,3)), checked(geometry.average_gradient,(n,8,3)),
            checked(velocity,(n,8,3)), checked(geometry.lumped_mass,(n,8)),
            checked(geometry.volume,(n,)),
            *[checked(coefficients[name],(n,)) for name in
              ('density','wave_speed','characteristic_length','linear','quadratic')]), workers, executor)
        if np.any(np.frombuffer(raw[-1], dtype=np.int32)):
            return reference()
        return BulkViscosityResponse(*(
            np.frombuffer(value, dtype=float).reshape(shape)
            for value, shape in zip(raw[:-1], ((n,8,3), (n,), (n,), (n,), (n,)), strict=True)))

    return kinematics, viscosity


def gather_callback(*, workers=1, executor=None):
    from .. import _body_pipeline
    validate_cell_workers(workers)

    def gather(values, cell_nodes):
        # Check indices while copying disjoint cells. Never mutate or cache the
        # solver's live nodal data, connectivity, or previous trial's output.
        raw, = _body_pipeline.auxiliary(2, (values, cell_nodes), workers, executor)
        return np.frombuffer(raw, dtype=float).reshape(len(cell_nodes), 8, 3)

    return gather
