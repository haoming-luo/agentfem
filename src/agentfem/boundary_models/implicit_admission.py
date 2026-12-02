# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared capability gate for the bounded affine implicit-contact Operator."""

from __future__ import annotations

from .contact_pair import RigidContactPair
from .convex_polyhedron import ConvexPolyhedralRigidSurface
from .closed_polyhedron import ClosedTriangulatedRigidSolid
from .rigid import RigidPlaneSurface, SmoothRigidSurface, TriangulatedRigidSurface


def fixed_plane_mpi_supported(boundaries, space, *, integration="gauss") -> bool:
    """One fixed frictionless analytical plane on CG1 tetrahedral solids."""
    import numpy as np

    boundaries = tuple(boundaries)
    if len(boundaries) != 1 or not isinstance(boundaries[0], RigidContactPair):
        return False
    pair = boundaries[0]
    domain = space.mesh
    return (
        isinstance(pair.rigid_body.surface, RigidPlaneSurface)
        and pair.rigid_body.motion_schedule is None and pair.friction is None
        and pair.law.invalid_policy == "reject"
        and np.asarray(pair.law.penalty).ndim == 0
        and integration == "gauss"
        and domain.topology.dim == domain.geometry.dim == 3
        and domain.topology.cell_name() == "tetrahedron"
        and space.element.basix_element.degree == 1
        and domain.geometry.cmaps[0].degree == 1
    )


def affine_rigid_contact_assets_supported(boundaries) -> bool:
    """Validate the bounded affine contact assets independently of a Model."""

    boundaries = tuple(boundaries)
    if not boundaries:
        return True
    if not all(isinstance(pair, RigidContactPair) for pair in boundaries):
        return False
    if len({pair.name for pair in boundaries}) != len(boundaries):
        return False
    return all(
        pair.slave_boundary.domain.comm.size == 1
        and isinstance(pair.rigid_body.surface, (
            TriangulatedRigidSurface, SmoothRigidSurface, ConvexPolyhedralRigidSurface,
            ClosedTriangulatedRigidSolid,
        ))
        and (
            pair.rigid_body.motion_schedule is None
            or (
                pair.rigid_body.motion_schedule.start_time == 0.0
                and pair.rigid_body.motion_schedule.end_time == 1.0
                and pair.rigid_body.motion_schedule.amplitude is None
            )
        )
        and (
            pair.friction is None
            or isinstance(pair.rigid_body.surface, (
                RigidPlaneSurface, ConvexPolyhedralRigidSurface,
                TriangulatedRigidSurface, ClosedTriangulatedRigidSolid,
            ))
        )
        and pair.law.invalid_policy == "reject"
        for pair in boundaries
    )


def affine_rigid_contact_supported(model) -> bool:
    """Named serial rigid pairs may share the affine J2 Operator lifecycle."""

    return affine_rigid_contact_assets_supported(
        getattr(model, "boundary_models", ()),
    )


def affine_fixed_contact_supported(model) -> bool:
    """Preserve the historical fixed-tool-only predicate for extensions."""

    return affine_rigid_contact_supported(model) and all(
        pair.rigid_body.motion_schedule is None
        for pair in getattr(model, "boundary_models", ())
    )


__all__ = [
    "affine_fixed_contact_supported",
    "affine_rigid_contact_assets_supported",
    "affine_rigid_contact_supported",
]
