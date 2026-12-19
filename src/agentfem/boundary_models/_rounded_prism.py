# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Orthogonal extrusion of a rounded rectangle, with a rolled working edge."""
from dataclasses import dataclass

import numpy as np

from .rigid import (SmoothRigidSurface, SurfaceGapDifferential, SurfaceProjection,
                    _finite_nonnegative, _finite_vector, _positive_radius, _projection_query, _sha256_geometry)


def _rounded_max(q):
    """Euclidean distance to the negative quadrant, negative inside it."""
    pos = np.maximum(q, 0.)
    length = np.hypot(pos[:, 0], pos[:, 1])
    curved = length > 0
    weight = np.eye(2)[q.argmax(axis=1)]
    weight[curved] = pos[curved] / length[curved, None]
    inv = np.divide(1., length, out=np.zeros_like(length), where=(pos > 0).all(axis=1))
    tie = ~curved & (q[:, 0] == q[:, 1])
    return np.where(curved, length, q.max(axis=1)), weight, inv, tie


@dataclass(frozen=True, kw_only=True)
class RoundedPrism(SmoothRigidSurface):
    """Semi-infinite tool with an XY footprint and a flat end at center[2].

    Widths are full dimensions at the vertical walls. normal_z points out
    of the flat face. With aperture=True the rectangle is an opening.
    edge_radius=0 describes an unfilleted rim. At a sharp edge or
    medial tie there is no unique loaded normal and projection fails.
    Positive gap is free space. Use shell_surface translation to move it.
    """
    center: tuple
    size: tuple
    corner_radius: float
    edge_radius: float
    normal_z: int
    aperture: bool = False
    name: str = "rounded_prism"
    dimension = 3

    def __post_init__(self):
        for key, n in (("center", 3), ("size", 2)):
            a = _finite_vector(getattr(self, key), name=key, dimension=n)
            object.__setattr__(self, key, tuple(map(float, a)))
        object.__setattr__(self, "corner_radius", _positive_radius(self.corner_radius))
        object.__setattr__(self, "edge_radius", _finite_nonnegative(self.edge_radius, name="edge_radius"))
        if (not isinstance(self.aperture, bool) or isinstance(self.normal_z, bool)
                or self.normal_z not in (-1, 1) or not isinstance(self.name, str) or not self.name.strip()):
            raise ValueError("Expected aperture boolean, normal_z of +1 or -1 and a tool name.")
        if min(self.size) <= 2*self.corner_radius or (not self.aperture and self.edge_radius >= self.corner_radius):
            raise ValueError("Corner radius must fit the footprint and exceed the external edge radius.")

    @property
    def geometry_fingerprint(self):
        return _sha256_geometry("rounded_prism", np.asarray((*self.center, *self.size, self.corner_radius,
            self.edge_radius, self.normal_z, self.aperture), dtype="<f8"))

    def summary(self):
        return dict(kind="rounded_prism", dimension=3, **vars(self), geometry_fingerprint=self.geometry_fingerprint)

    def _evaluate(self, x, motion):
        if motion is not None:
            raise ValueError("Use a shell_surface translation for a rounded prism.")
        y = x - self.center
        xy = y[:, :2]
        sign = -1 if self.aperture else 1
        r = self.edge_radius
        d, w, k, tie = _rounded_max(abs(xy) - .5*np.asarray(self.size) + self.corner_radius)
        planar = sign * (d - self.corner_radius)
        gap, v, h, seam = _rounded_max(np.column_stack((planar, self.normal_z*y[:, 2])) + r)
        # A change of nearest side has no effect on a horizontal flat.
        singular = seam | ((v[:, 0] != 0) & (tie | ((xy == 0) & (w != 0)).any(axis=1)))
        a = sign*w*np.where(xy < 0, -1., 1.)
        z = self.normal_z
        n = np.column_stack((v[:, 0, None]*a, z*v[:, 1]))
        t = np.column_stack((-v[:, 1, None]*a, z*v[:, 0]))
        H = h[:, None, None]*t[:, :, None]*t[:, None, :]
        b = np.column_stack((-a[:, 1], a[:, 0]))
        H[:, :2, :2] += (sign*k*v[:, 0])[:, None, None]*b[:, :, None]*b[:, None, :]
        return gap-r, n, H, singular

    def _project(self, x, motion, maximum_distance, contact):
        g, n, H, singular = self._evaluate(x, motion)
        # A nearest-wall tie in free space carries zero contact traction and
        # zero contact tangent. Never use that convention on a loaded face.
        valid = ~singular | ((g > 0) & contact)
        if maximum_distance is not None:
            valid &= abs(g) <= _finite_nonnegative(maximum_distance, name="Maximum distance")
        p = SurfaceProjection(self.name, "rounded_prism", x, x-g[:, None]*n, n, g, valid,
             np.where(valid,"ok","no_candidate"), "rounded_rectangle", geometry_fingerprint=self.geometry_fingerprint)
        return p,H

    def project(self, points, *, motion=None, factor=0., maximum_distance=None):
        x = _projection_query(points, dimension=3, geometry="Rounded prism")
        return self._project(x, motion, maximum_distance, False)[0]

    def gap_differential(self, projection, *, motion=None, factor=0.):
        self._checked_projection(projection)
        g,n,H,singular = self._evaluate(projection.query_points, motion)
        if singular.any() or not np.allclose(g,projection.signed_gaps) or not np.allclose(n,projection.normals):
            raise ValueError("Undefined projection or inconsistent pose.")
        return SurfaceGapDifferential(projection, H)
