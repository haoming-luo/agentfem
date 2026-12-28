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
    quadrature_degree: int = 4

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Name the spatial contact pair.")
        if self.thickness_mode not in ("fixed_nominal", "isochoric"):
            raise ValueError(f"{self.name}: choose thickness_mode='fixed_nominal' or 'isochoric'.")
        if (not isinstance(self.quadrature_degree, (int, np.integer))
                or not 4 <= self.quadrature_degree <= 32):
            raise ValueError(f"{self.name}: contact quadrature_degree must be an integer in [4, 32].")
        object.__setattr__(self, "quadrature_degree", int(self.quadrature_degree))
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
            # Preserve the identity of all existing default-rule checkpoints.
            **({"quadrature_degree": self.quadrature_degree} if self.quadrature_degree != 4 else {}),
            motion="translation",
            gap="positive_separated",
            parallel="serial",
            **({"force_control": self.force_control.summary()} if self.force_control else {}),
        )


def _quadrature_rejection(domain, pairs):
    if any(isinstance(p, ShellSurfaceContact) and p.quadrature_degree != 4 for p in pairs):
        from dolfinx import has_petsc
        if not has_petsc or domain.topology.cell_name() != "quadrilateral":
            return "Refined contact quadrature requires a JIT-enabled Q1 shell."
    return None


class AmbiguousProjection(ValueError):
    """A trial location lacks a unique closest point. Never accept it."""


class ToolProjector:
    """One immutable reference tree. Only translation changes during Newton."""

    def __init__(self, pair, *, motion_window=False):
        self.pair = pair
        self.surface = pair.body.surface
        self.tree = None
        if isinstance(self.surface, TriangulatedRigidSurface):
            from ._batch_triangle import FeatureSearch

            self.tree = triangle_surface_bvh(self.surface)
            self.search = FeatureSearch(self.tree, motion_window=motion_window)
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
        slots = c.facet_slots
        if slots is None:
            slots = self.order[np.searchsorted(self.ordered_ids, c.entity_ids)]
        # Accumulate the three barycentric tests without reducing a long
        # sequence of tiny rows. Only boundary samples can touch a free rim.
        degree = np.add(boundary[:, 0], boundary[:, 1], dtype=np.uint8)
        degree += boundary[:, 2]
        on_feature = np.flatnonzero(degree)
        outside = np.zeros(len(local), bool)
        outside[on_feature] = np.any(
            boundary[on_feature] & (surface.edge_neighbors[slots[on_feature]] < 0), axis=1)
        if self.pair.rim == "reject" and np.any(outside & (gap <= 0)):
            i = np.flatnonzero(outside & (gap <= 0))[0]
            raise ValueError(f"{self.pair.name}: active free rim at sample {i}.")
        # One neighbour at an edge; a variable-size star at a vertex.
        # Expand only the incident faces, not a dense point x triangle table.
        edge = np.flatnonzero((degree == 1) & ~outside)
        vertex = np.flatnonzero((degree > 1) & ~outside)
        incident = [edge]
        neighbors = [surface.edge_neighbors[slots[edge], boundary[edge].argmax(axis=1)]]
        if len(vertex):
            ids = surface.triangles[slots[vertex], c.local_coordinates[vertex].argmax(axis=1)]
            leaves = self.search.rim_vertices[ids]
            rim = vertex[leaves]
            if self.pair.rim == "reject" and np.any(gap[rim] <= 0):
                i = rim[np.flatnonzero(gap[rim] <= 0)[0]]
                raise ValueError(f"{self.pair.name}: active free rim at sample {i}.")
            outside[rim] = True
            if not hasattr(self, "_stars"):
                flat = surface.triangles.ravel()
                self._stars = (np.argsort(flat)//3, np.r_[0, np.cumsum(np.bincount(flat))])
            order, offsets = self._stars
            ids = ids[~leaves]
            count = offsets[ids+1] - offsets[ids]
            incident.append(np.repeat(vertex[~leaves], count))
            starts = offsets[ids] - np.cumsum(count) + count
            neighbors.append(order[np.repeat(starts, count) + np.arange(count.sum())])
        rows = np.concatenate(incident)
        adjacent = surface.facet_normals[np.concatenate(neighbors)]
        changed = np.any(abs(adjacent-normals[rows]) > 1.e-10, axis=1)
        # Coplanar neighbours keep the facet normal and a zero Hessian.
        corners = np.zeros(len(local), bool)
        corners[rows[changed]] = True
        idx = np.flatnonzero(corners)
        if len(idx):
            distance = np.linalg.norm(r[idx], axis=1)
            singular = distance <= surface.tolerance
            if singular.any():
                i = idx[np.flatnonzero(singular)[0]]
                raise ValueError(f"{self.pair.name}: non-smooth zero gap at sample {i}.")
            ambiguous = ((np.abs(gap[rows]) <= surface.tolerance)
                         | (np.einsum("ij,ij->i", adjacent, r[rows])*gap[rows] <= 0))
            invalid = corners[rows] & ambiguous
            if invalid.any():
                i = rows[np.flatnonzero(invalid)[0]]
                raise ValueError(f"{self.pair.name}: ambiguous oriented edge at sample {i}.")
            gap[idx] = np.copysign(distance, gap[idx])
            normals[idx] = r[idx]/gap[idx, None]
            Q = np.broadcast_to(np.eye(3), (len(idx), 3, 3)).copy()
            edges = degree[idx] == 1
            if edges.any():
                subset = idx[edges]
                nodes = surface.triangles[slots[subset]][~boundary[subset]].reshape(-1, 2)
                direction = surface.vertices[nodes[:, 0]] - surface.vertices[nodes[:, 1]]
                direction /= np.linalg.norm(direction, axis=1)[:, None]
                Q[edges] -= direction[:, :, None]*direction[:, None, :]
            H[idx] = (Q - normals[idx, :, None]*normals[idx, None, :])/gap[idx, None, None]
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
