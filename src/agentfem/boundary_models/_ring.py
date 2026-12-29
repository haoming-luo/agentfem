# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical ring tool. Exterior-positive gap, unique projection away from both axes."""

from dataclasses import dataclass

import numpy as np

from .rigid import (
    SmoothRigidSurface,
    SurfaceGapDifferential,
    SurfaceProjection,
    _finite_nonnegative,
    _finite_vector,
    _positive_radius,
    _projection_query,
    _sha256_geometry,
    _transformed_point_and_direction,
)


@dataclass(frozen=True)
class RigidTorusSurface(SmoothRigidSurface):
    center: tuple
    axis: tuple
    major_radius: float
    minor_radius: float
    name: str = "ring"
    dimension = 3

    def __post_init__(self):
        center = _finite_vector(self.center, name="center", dimension=3)
        axis = _finite_vector(self.axis, name="axis", dimension=3)
        R = _positive_radius(self.major_radius)
        r = _positive_radius(self.minor_radius)
        length = np.linalg.norm(axis)
        if R <= r or not 0 < length < np.inf or not str(self.name).strip():
            raise ValueError("Expected major > minor radius, a nonzero torus axis and a name.")
        object.__setattr__(self, "center", tuple(map(float, center)))
        object.__setattr__(self, "axis", tuple(map(float, axis / length)))
        object.__setattr__(self, "major_radius", R)
        object.__setattr__(self, "minor_radius", r)

    @property
    def geometry_fingerprint(self):
        return _sha256_geometry(
            "rigid_torus",
            np.asarray((*self.center, *self.axis, self.major_radius, self.minor_radius), dtype="<f8"),
        )

    def summary(self):
        return dict(
            kind="rigid_torus",
            name=self.name,
            dimension=3,
            center=self.center,
            axis=self.axis,
            major_radius=self.major_radius,
            minor_radius=self.minor_radius,
            geometry_fingerprint=self.geometry_fingerprint,
            admissible_side="exterior",
        )

    def _frame(self, x, motion, factor):
        c, a = _transformed_point_and_direction(
            np.asarray(self.center), np.asarray(self.axis), motion=motion, factor=factor
        )
        y = x - c
        planar = y - (y @ a)[:, None] * a
        rho = np.linalg.norm(planar, axis=1)
        tol = 64 * np.finfo(float).eps * self.major_radius
        if np.any(rho <= tol):
            raise ValueError("Torus projection is singular on the axis.")
        radial = planar / rho[:, None]
        d = y - self.major_radius * radial
        length = np.linalg.norm(d, axis=1)
        if np.any(length <= tol):
            raise ValueError("Torus projection is singular on the centre circle.")
        return d / length[:, None], length, rho, np.cross(a, radial)

    def project(self, points, *, motion=None, factor=0.0, maximum_distance=None):
        x = _projection_query(points, dimension=3, geometry="Torus")
        n, length, _, _ = self._frame(x, motion, factor)
        gap = length - self.minor_radius
        valid = np.ones(len(x), bool)
        if maximum_distance is not None:
            valid = abs(gap) <= _finite_nonnegative(maximum_distance, name="Maximum distance")
        return SurfaceProjection(
            self.name,
            "rigid_torus",
            x,
            x - gap[:, None] * n,
            n,
            gap,
            valid,
            np.where(valid, "ok", "no_candidate"),
            "exact_ring",
            geometry_fingerprint=self.geometry_fingerprint,
        )

    def gap_differential(self, projection, *, motion=None, factor=0.0):
        self._checked_projection(projection)
        n, length, rho, t = self._frame(projection.query_points, motion, factor)
        if not np.allclose(n, projection.normals, rtol=0, atol=1.0e-12) or not np.allclose(
            length - self.minor_radius, projection.signed_gaps, rtol=1.0e-12, atol=1.0e-12
        ):
            raise ValueError("Torus and projection pose differ.")
        H = (
            np.eye(3)
            - n[:, :, None] * n[:, None, :]
            - (self.major_radius / rho)[:, None, None] * t[:, :, None] * t[:, None, :]
        ) / length[:, None, None]
        return SurfaceGapDifferential(projection, H)


def rigid_torus(center, axis, major_radius, minor_radius, *, name="ring"):
    """Full circular ring, useful for a rounded annular support."""
    return RigidTorusSurface(center, axis, major_radius, minor_radius, name)
