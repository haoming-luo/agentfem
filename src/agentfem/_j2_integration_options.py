# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration option checks shared by the strong and affine solid J2 Steps."""
from __future__ import annotations

import numpy as np

from .step_providers import StepRequest


def integration_rejection_reason(model, request: StepRequest) -> str | None:
    """First integration error, shared by Step selection and diagnostics."""
    reason = _finite_j2_bulk_quadrature_rejection_reason(request)
    for check in (_contact_quadrature_rejection_reason,
                  _contact_integration_rejection_reason,
                  _initial_contact_bound_rejection_reason):
        if reason is not None:
            break
        reason = check(model, request)
    return reason


def _contact_quadrature_rejection_reason(model, request: StepRequest) -> str | None:
    """Keep a deliberately bounded contact integration option fail-closed."""

    selected = request.options.get("contact_quadrature_degree")
    if selected is None:
        return None
    from .boundary_models import RigidContactPair

    if (
        isinstance(selected, (bool, np.bool_))
        or not isinstance(selected, (int, np.integer))
        or int(selected) not in (5, 7, 9, 11)
    ):
        return "AFM-CONTACT-QUADRATURE: degree must be 5, 7, 9 or 11."
    pairs = tuple(getattr(model, "boundary_models", ()))
    if not pairs or not all(isinstance(item, RigidContactPair) for item in pairs):
        return (
            "AFM-CONTACT-QUADRATURE: explicit degree requires registered "
            "RigidContactPair assets, not a legacy or absent contact law."
        )
    target_value = getattr(request.target, "value", None)
    function_space = getattr(target_value, "function_space", None)
    domain = getattr(function_space, "mesh", None)
    if (
        domain is None
        or str(domain.topology.cell_name()) not in {"tetrahedron", "hexahedron"}
        or int(function_space.element.basix_element.degree) not in (1, 2)
        or int(domain.geometry.cmaps[0].degree) not in (1, 2)
    ):
        return (
            "AFM-CONTACT-QUADRATURE: explicit degree currently requires "
            "a CG1/CG2 tetrahedral or hexahedral displacement and "
            "first- or second-order geometry."
        )
    return None


def _initial_contact_bound_rejection_reason(model, request: StepRequest) -> str | None:
    """Keep a requested *certified* reference overlap bound out of sampled paths.

    The lower-level contact provider checks the actual nodal extrema. This
    inexpensive admission check mirrors its geometric proof prerequisites,
    without projecting or assembling during a capability probe.
    """

    from .boundary_models import RigidContactPair
    from .boundary_models.contact_integration_modes import (
        resolve_contact_integration_modes,
    )
    from .boundary_models.initial_gap_bound import initial_gap_bound_method

    bounded = tuple(
        pair for pair in getattr(model, "boundary_models", ())
        if isinstance(pair, RigidContactPair)
        and pair.initial_penetration_limit is not None
    )
    if not bounded:
        return None
    pairs = tuple(
        pair for pair in getattr(model, "boundary_models", ())
        if isinstance(pair, RigidContactPair)
    )
    try:
        modes = dict(zip(
            (pair.name for pair in pairs),
            resolve_contact_integration_modes(
                pairs, request.options.get("contact_integration", "gauss"),
            ),
            strict=True,
        ))
    except ValueError as exc:
        return str(exc)
    value = getattr(request.target, "value", None)
    space = getattr(value, "function_space", None)
    domain = getattr(space, "mesh", None)
    degree = getattr(getattr(space, "element", None), "basix_element", None)
    cell_name = None if domain is None else str(domain.topology.cell_name())
    facet_topology = {
        "tetrahedron": "triangle",
        "hexahedron": "quadrilateral",
    }.get(cell_name, "unsupported")
    if (
        domain is None
        or degree is None
        or any(
            initial_gap_bound_method(
                pair.rigid_body.surface,
                interpolation_degree=int(degree.degree),
                geometry_degree=int(domain.geometry.cmaps[0].degree),
                facet_topology=facet_topology,
                contact_integration=modes[pair.name],
            ) is None
            for pair in bounded
        )
    ):
        return (
            "AFM-CONTACT-INITIAL-BOUND: initial_penetration_limit requires "
            "first-order reference geometry with an analytical plane "
            "(CG1 or CG2 displacement), or first-order slave interpolation "
            "and geometry with an analytical radial partition, reviewed closed-solid "
            "triangular signed distance, or an open sheet admitted by "
            "reviewed_planar_branch_partition; "
            "other sampled gaps are not a certified face-wise bound."
        )
    return None


def _contact_integration_rejection_reason(model, request: StepRequest) -> str | None:
    """Admit the changing trial partition only where its affine proof applies."""

    augmentation_problem = _normal_augmentation_rejection_reason(model, request)
    if augmentation_problem is not None:
        return augmentation_problem
    selected = request.options.get("contact_integration", "gauss")
    from .boundary_models.contact_integration_modes import (
        CONTACT_INTEGRATION_MODES, resolve_contact_integration_modes,
    )

    if isinstance(selected, str) and selected == "gauss":
        return None
    if isinstance(selected, str) and selected not in CONTACT_INTEGRATION_MODES:
        return "AFM-CONTACT-PARTITION: unknown contact_integration option."
    from .boundary_models import (
        ClosedTriangulatedRigidSolid, ConvexPolyhedralRigidSurface,
        RigidContactPair, RigidCylinderSurface, RigidPlaneSurface,
        RigidSphereSurface, TriangulatedRigidSurface,
    )

    pairs = tuple(getattr(model, "boundary_models", ()))
    if not pairs or not all(isinstance(item, RigidContactPair) for item in pairs):
        return (
            "AFM-CONTACT-PARTITION: named rigid contact pairs are required "
            "for trial active integration."
        )
    try:
        modes = resolve_contact_integration_modes(pairs, selected)
    except ValueError as exc:
        return str(exc)
    required_surface = {
        "planar_active_partition": RigidPlaneSurface,
        "convex_feature_partition": ConvexPolyhedralRigidSurface,
        "closed_planar_branch_partition": ClosedTriangulatedRigidSolid,
        "reviewed_planar_branch_partition": (
            ClosedTriangulatedRigidSolid, TriangulatedRigidSurface,
        ),
        "radial_active_partition": (RigidSphereSurface, RigidCylinderSurface),
        "certified_closed_two_feature_research": ClosedTriangulatedRigidSolid,
    }

    if any(
        mode == "certified_closed_two_feature_research"
        and item.friction is not None
        for item, mode in zip(pairs, modes, strict=True)
    ):
        return (
            "AFM-CONTACT-RESEARCH: certified faces have no tangential friction "
            "law; a separately reviewed point pair may still use one."
        )

    if (any(
        mode != "gauss" and (
            not isinstance(item.rigid_body.surface, required_surface[mode])
            or (mode == "radial_active_partition"
                and item.rigid_body.surface.dimension != 3)
            or item.friction is not None
            or np.asarray(item.law.penalty).ndim != 0
        ) for item, mode in zip(pairs, modes, strict=True)
    ) or (any(mode != "gauss" for mode in modes)
          and request.options.get("contact_quadrature_degree") is not None)):
        return (
            "AFM-CONTACT-PARTITION: trial active partition requires "
            "frictionless analytical-plane, analytical radial, certified "
            "convex, reviewed per-face planar-branch, or opt-in certified "
            "closed two-feature research rigid pairs "
            "(matching the selected mode), scalar penalty and the "
            "default contact quadrature rule."
        )
    if all(mode == "gauss" for mode in modes):
        return None
    value = getattr(request.target, "value", None)
    space = getattr(value, "function_space", None)
    domain = getattr(space, "mesh", None)
    if (domain is None or str(domain.topology.cell_name()) != "tetrahedron"
            or int(space.element.basix_element.degree) != 1
            or int(domain.geometry.cmaps[0].degree) != 1):
        return (
            "AFM-CONTACT-PARTITION: only CG1, first-order tetrahedral "
            "slave triangles have the bounded active partition."
        )
    return None


def _normal_augmentation_rejection_reason(model, request: StepRequest) -> str | None:
    selected = request.options.get("normal_augmentation")
    if selected is None:
        return None
    from .steps import NormalAugmentationOptions
    from .boundary_models import RigidContactPair, RigidPlaneSurface
    from .constraints import AbaqusPeriodicConstraint, constraint_assets

    reason = (
        "AFM-CONTACT-AL-SCOPE: normal augmentation requires one fixed or translating frictionless "
        "analytical plane, scalar penalty, serial CG1 tetrahedra and ordinary "
        "strong boundaries or disjoint reduced normal MPC rows; "
        "no mixed fields, rotating tools or changing trace."
    )
    if not isinstance(selected, NormalAugmentationOptions):
        return "AFM-CONTACT-AL-OPTIONS: use steps.normal_augmentation(...)."
    pairs = tuple(getattr(model, "boundary_models", ()))
    constraints = request.options.get("constraints")
    if constraints is None:
        constraints = getattr(model, "constraints", ())
    if (
        len(pairs) != 1 or not isinstance(pairs[0], RigidContactPair)
        or not isinstance(pairs[0].rigid_body.surface, RigidPlaneSurface)
        or pairs[0].rigid_body.surface.dimension != 3
        or pairs[0].friction is not None
        or (pairs[0].rigid_body.motion_schedule is not None
            and np.any(np.asarray(pairs[0].rigid_body.motion_schedule.motion.rotation) != 0.))
        or np.asarray(pairs[0].law.penalty).ndim != 0
        or request.options.get("contact_integration", "gauss") != "gauss"
        or request.options.get("contact_quadrature_degree") is not None
        or getattr(request.target, "kind", None) == "displacement_pressure"
    ):
        return reason
    space = getattr(getattr(request.target, "value", None), "function_space", None)
    domain = getattr(space, "mesh", None)
    if (
        domain is None or domain.comm.size != 1
        or str(domain.topology.cell_name()) != "tetrahedron"
        or int(space.element.basix_element.degree) != 1
        or int(domain.geometry.cmaps[0].degree) != 1
    ):
        return reason
    from .boundary_models._augmented_plane_trial_provider import (
        validate_free_plane_normal_rows, validate_affine_plane_normal_rows,
    )
    from .boundary_models.dolfinx_contact_trace import dolfinx_boundary_region_contact_trace
    from .boundary_models.trace_policy import RigidContactTracePolicy

    try:
        adapter = dolfinx_boundary_region_contact_trace(
            pairs[0].slave_boundary, space, integration="nodal_lumped",
        )
        adapter = RigidContactTracePolicy(
            "nodal_lumped", coalesce_nodes=True,
        ).apply(adapter, pairs[0])
        assets = constraint_assets(constraints)
        affine = tuple(item for item in assets if isinstance(item, AbaqusPeriodicConstraint))
        if affine:
            if len(assets) != 1:
                return reason
            validate_affine_plane_normal_rows(
                adapter.trace, pairs[0].rigid_body.surface.normal, affine[0].reduction(0.),
            )
            return None
        bcs = tuple(getattr(item, "bc", item) for item in assets)
        dof_arrays = [
            np.asarray(bc.dof_indices()[0], dtype=np.int64) for bc in bcs
            if callable(getattr(bc, "dof_indices", None))
        ]
        constrained = np.unique(np.concatenate(dof_arrays)) if dof_arrays else ()
        validate_free_plane_normal_rows(adapter.trace, pairs[0].rigid_body.surface.normal, constrained)
    except (ValueError, TypeError, NotImplementedError) as exc:
        return str(exc)
    return None


def _finite_j2_bulk_quadrature_rejection_reason(request: StepRequest) -> str | None:
    """Reject a known underintegrated Q2-hex J2 request before Step creation."""

    selected = request.options.get("quadrature_degree")
    if selected is None:
        return None  # The builder selects the safe ordinary Q2-hex default.
    target_value = getattr(request.target, "value", None)
    function_space = getattr(target_value, "function_space", None)
    domain = getattr(function_space, "mesh", None)
    element = getattr(function_space, "element", None)
    basix_element = getattr(element, "basix_element", None)
    if (
        domain is not None
        and str(domain.topology.cell_name()) == "hexahedron"
        and basix_element is not None
        and int(basix_element.degree) == 2
        and isinstance(selected, (int, np.integer))
        and not isinstance(selected, (bool, np.bool_))
        and int(selected) < 4
    ):
        return (
            "AFM-J2-QUADRATURE: CG2 hexahedral finite-strain J2 requires "
            "bulk quadrature degree >= 4; lower-order integration can leave "
            "uncontrolled modes."
        )
    return None
