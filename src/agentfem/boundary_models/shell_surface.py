# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Oriented physical shell faces against translating 3-D tools."""

from dataclasses import dataclass
import numpy as np

from ._profile_contact import ForceControlledTranslation
from .contact_response import FrictionlessPenaltyContactLaw
from .contact_friction import PenaltyCoulombFrictionLaw
from .rigid import SmoothRigidSurface, TriangulatedRigidSurface, SurfaceProjection
from .rigid_body import RigidBody
from .search import triangle_surface_bvh


@dataclass(frozen=True, kw_only=True)
class ShellSurfaceContact:
    """Contact per reference midsurface area. Positive gap means separated.

    Side follows the reference director, not the global vertical. The offset
    is half the nominal gauge by default. For nearly incompressible forming
    use thickness_mode='isochoric' to scale it by inverse area stretch.
    Both modes measure traction per undeformed area. For a triangle
    tool, normals point into the admissible space. Explicitly choose 'leave'
    to end contact outside an open rim or 'reject' to diagnose an active rim.
    """

    name: str
    body: RigidBody
    side: str
    law: FrictionlessPenaltyContactLaw
    friction: PenaltyCoulombFrictionLaw | None = None
    region: object = None
    rim: str | None = None
    initial_penetration_limit: float = 0.0
    translation: tuple | None = None
    force_control: ForceControlledTranslation | None = None
    thickness_mode: str = "fixed_nominal"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Name the spatial contact pair.")
        if self.thickness_mode not in ("fixed_nominal", "isochoric"):
            raise ValueError(f"{self.name}: choose thickness_mode='fixed_nominal' or 'isochoric'.")
        if self.side not in ("top", "bottom"):
            raise ValueError(f"{self.name}: specify shell side 'top' or 'bottom'.")
        if not isinstance(self.body, RigidBody) or self.body.dimension != 3:
            raise TypeError(f"{self.name}: expected a 3-D tool. Use ShellContact for a profile.")
        tool = self.body.surface
        if isinstance(tool, TriangulatedRigidSurface):
            if self.rim not in ("leave", "reject"):
                raise ValueError(f"{self.name}: oriented triangles require rim='leave' or 'reject'.")
        elif not isinstance(tool, SmoothRigidSurface) or self.rim is not None:
            raise ValueError(f"{self.name}: use an oriented triangle tool or smooth surface without rim.")
        schedule = self.body.motion_schedule
        control = self.force_control
        if control is not None:
            if not isinstance(control, ForceControlledTranslation) or len(control.direction) != 3:
                raise ValueError(f"{self.name}: provide a ForceControlledTranslation with a 3D unit axis.")
            if self.translation is not None or schedule is not None:
                raise ValueError(f"{self.name}: choose force control or prescribed translation.")
            if not control.target.serializable or control.target.kind == "custom":
                raise ValueError(f"{self.name}: use a scalar or serializable physical-time force target.")
        if self.translation is not None:
            from ..amplitudes import Amplitude

            if (
                schedule is not None
                or not isinstance(self.translation, tuple)
                or len(self.translation) != 3
                or not all(
                    isinstance(a, Amplitude) and a.serializable and a.kind != "custom"
                    for a in self.translation
                )
            ):
                raise ValueError(f"{self.name}: supply three serializable translation amplitudes only.")
        if schedule and any(schedule.motion.rotation):
            raise ValueError(f"{self.name}: prescribe translation only, not rigid rotation.")
        if (
            not isinstance(self.law, FrictionlessPenaltyContactLaw)
            or np.ndim(self.law.penalty)
            or self.law.invalid_policy != "reject"
        ):
            raise ValueError(
                f"{self.name}: use a scalar frictionless_penalty_contact_law with reject policy."
            )
        if self.friction is not None and (
            not isinstance(self.friction, PenaltyCoulombFrictionLaw)
            or np.ndim(self.friction.tangential_penalty)
        ):
            raise ValueError(f"{self.name}: use a scalar penalty Coulomb law.")
        if self.region is not None:
            from ..mesh import CellRegion

            if not isinstance(self.region, CellRegion):
                raise TypeError(f"{self.name}: expected a shell cell region.")
        if not np.isfinite(self.initial_penetration_limit) or self.initial_penetration_limit < 0:
            raise ValueError(f"{self.name}: initial penetration limit must be finite and nonnegative.")

    def position(self, time, *, travel=None):
        if self.force_control is not None:
            if travel is None and time != 0.0:
                raise ValueError(f"{self.name}: need the equilibrated travel for a force-controlled tool.")
            return np.asarray(self.force_control.direction) * (0.0 if travel is None else travel)
        if self.translation is not None:
            values = np.array([a(time) for a in self.translation])
            if not np.isfinite(values).all():
                raise ValueError(f"{self.name}: nonfinite tool translation.")
            return values
        schedule = self.body.motion_schedule
        if schedule is None:
            return np.zeros(3)
        return np.asarray(schedule.motion.translation) * schedule.factor_at(time)

    def summary(self):
        return dict(
            kind="shell_surface_contact",
            name=self.name,
            side=self.side,
            translation=[a.summary() for a in self.translation] if self.translation else None,
            region=None if self.region is None else self.region.summary(),
            body=self.body.summary(),
            law=self.law.summary(),
            rim=self.rim,
            friction=self.friction.summary() if self.friction else None,
            initial_penetration_limit=self.initial_penetration_limit,
            area="reference_midsurface",
            thickness=self.thickness_mode,
            motion="translation",
            gap="positive_separated",
            parallel="serial",
            **({"force_control": self.force_control.summary()} if self.force_control else {}),
        )


class AmbiguousProjection(ValueError):
    """A trial location lacks a unique closest point. Never accept it."""


class ToolProjector:
    """One immutable reference tree. Only translation changes during Newton."""

    def __init__(self, pair):
        self.pair = pair
        self.surface = pair.body.surface
        self.tree = None
        if isinstance(self.surface, TriangulatedRigidSurface):
            from ._batch_triangle import FeatureSearch

            self.tree = triangle_surface_bvh(self.surface)
            self.search = FeatureSearch(self.tree)
            self.order = np.argsort(self.surface.facet_ids)
            self.ordered_ids = self.surface.facet_ids[self.order]

    def evaluate(self, local):
        from ._rounded_prism import RoundedPrism
        if isinstance(self.surface, RoundedPrism):
            p, H = self.surface._project(local, None, None, True)
            if not p.all_valid:
                raise AmbiguousProjection(f"{self.pair.name}: ambiguous active tool projection.")
            return p, H, np.zeros(len(local), bool)
        if self.tree is None:
            projection = self.surface.project(local)
            if not projection.all_valid:
                raise ValueError(f"{self.pair.name}: undefined projection on analytical tool.")
            return projection, self.surface.gap_differential(projection).hessian, np.zeros(len(local), bool)

        # Tied facets sharing the same closest point can provide an edge
        # distance. Two different closest points have no unique derivative.
        surface = self.surface
        c = self.search.query(local, leave_rim=self.pair.rim == "leave")
        if np.any(c.ambiguous) or not c.has_candidate.all():
            i = np.flatnonzero(c.ambiguous | ~c.has_candidate)[0]
            raise AmbiguousProjection(
                f"{self.pair.name}: ambiguous closest points at sample {i}, "
                f"{local[i].tolist()}, nearest {c.closest_points[i].tolist()}."
            )
        normals = c.normals.copy()
        r = local - c.closest_points
        gap = np.einsum("ij,ij->i", normals, r)
        H = np.zeros((len(local), 3, 3))
        boundary = c.local_coordinates <= surface.tolerance / surface.scale
        slots = self.order[np.searchsorted(self.ordered_ids, c.entity_ids)]
        open_edge = self.surface.edge_neighbors < 0
        outside = np.any(boundary & open_edge[slots], axis=1)
        if self.pair.rim == "reject" and np.any(outside & (gap <= 0)):
            i = np.flatnonzero(outside & (gap <= 0))[0]
            raise ValueError(f"{self.pair.name}: active free rim at sample {i}.")
        for i in np.flatnonzero(boundary.any(axis=1) & ~outside):
            slot = slots[i]
            opposite = np.flatnonzero(boundary[i])
            adjacent = surface.edge_neighbors[slot, opposite]
            triangle = surface.triangles[slot]
            if len(opposite) > 1:
                vertex = triangle[np.argmax(c.local_coordinates[i])]
                if not hasattr(self, "_stars"):
                    self._stars = {}
                    for j, tri in enumerate(surface.triangles):
                        for v in tri:
                            self._stars.setdefault(v, []).append(j)
                star = np.asarray(self._stars[vertex])
                incident = surface.triangles[star] != vertex
                adjacent = surface.edge_neighbors[star][incident]
            if (adjacent < 0).any():
                if self.pair.rim == "reject" and gap[i] <= 0:
                    raise ValueError(f"{self.pair.name}: active free rim at sample {i}.")
                outside[i] = True
                continue
            # On a smooth facet interior H=0. At a unique nearest physical
            # edge or vertex, use the oriented distance to its affine span.
            if np.allclose(surface.facet_normals[adjacent], normals[i], rtol=0.0, atol=1.0e-10):
                continue
            distance = np.linalg.norm(r[i])
            if distance <= surface.tolerance:
                raise ValueError(f"{self.pair.name}: non-smooth zero gap at sample {i}.")
            if abs(gap[i]) <= surface.tolerance or np.any(
                (surface.facet_normals[adjacent] @ r[i]) * gap[i] <= 0
            ):
                raise ValueError(f"{self.pair.name}: ambiguous oriented edge at sample {i}.")
            gap[i] = np.copysign(distance, gap[i])
            normals[i] = r[i] / gap[i]
            Q = np.eye(3)
            if len(opposite) == 1:
                a, b = surface.vertices[triangle[~boundary[i]]]
                unit = (a - b) / np.linalg.norm(a - b)
                Q -= np.outer(unit, unit)
            H[i] = (Q - np.outer(normals[i], normals[i])) / gap[i]
        # Rim samples are excluded from integration, including friction.
        projection = SurfaceProjection(
            surface_name=surface.name,
            surface_kind="triangulated_rigid_surface",
            query_points=local,
            closest_points=c.closest_points,
            normals=normals,
            signed_gaps=gap,
            valid=np.ones(len(local), bool),
            status_codes=np.full(len(local), "ok"),
            method="oriented_feature_distance",
            entity_ids=c.entity_ids,
            geometry_fingerprint=surface.geometry_fingerprint,
        )
        return projection, H, outside
