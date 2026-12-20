# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local 2D circular fillet tangent to two semi-infinite orthogonal faces."""

from dataclasses import dataclass

import numpy as np

from .rigid import RigidSurface, SurfaceProjection


def _quadrant(a,b):
    """Signed distance to the solid {a<=0,b<=0} and its local gradient."""
    positive = np.column_stack((np.maximum(a,0.),np.maximum(b,0.)))
    distance = np.linalg.norm(positive,axis=1)
    gradient = np.divide(positive,distance[:,None],out=np.column_stack((a>=b,b>a)).astype(float),
                         where=distance[:,None]>0.)
    return distance+np.minimum(np.maximum(a,b),0.),gradient,(distance==0.)&(a==b)


@dataclass(frozen=True)
class RoundedCorner(RigidSurface):
    """Two orthogonal faces joined by a circular fillet in a 2D profile plane.

    Coordinates are in the caller's plane (for example x,z). The optional
    backstop ends the first tangent face at local coordinate -backstop.
    """
    center: tuple
    outward_axes: tuple
    radius: float
    backstop: float | None = None
    name: str = "rounded corner"

    def __post_init__(self):
        c, axes = np.asarray(self.center,float), np.asarray(self.outward_axes,float)
        if (c.shape != (2,) or axes.shape != (2,2) or not np.isfinite(c).all() or
                not np.allclose(axes@axes.T,np.eye(2),atol=1e-12,rtol=0.) or
                not np.isfinite(self.radius) or self.radius <= 0. or
                (self.backstop is not None and not (np.isfinite(self.backstop) and self.backstop > 0.))):
            raise ValueError("Expected finite center, orthonormal profile axes, positive radius and backstop.")
        object.__setattr__(self,"center",tuple(map(float,c)))
        object.__setattr__(self,"outward_axes",tuple(tuple(map(float,row)) for row in axes))

    @property
    def dimension(self):
        return 2

    def summary(self):
        return dict(kind="rounded_corner",name=self.name,dimension=2,center=self.center,
                    outward_axes=self.outward_axes,radius=self.radius,backstop=self.backstop)

    def signed_gap_form(self, point, *, translation=(0.,0.)):
        """Exterior-positive gap for numeric or symbolic point and translation."""
        return profile_gap_form(self, point, translation=translation)

    def project(self, points, *, motion=None, factor=0., maximum_distance=None):
        query = np.asarray(points,float)
        if query.ndim == 1:
            query = query.reshape(1,-1)
        if query.ndim != 2 or query.shape[1] != 2 or not np.isfinite(query).all():
            raise ValueError("Expected finite profile points with shape (count, 2).")
        center, axes = np.asarray(self.center), np.asarray(self.outward_axes)
        if motion is not None:
            if motion.dimension != 2:
                raise ValueError("Expected two-dimensional rigid motion.")
            pose = motion.state(factor)
            rotation = pose["rotation_matrix"]
            center = pose["reference_point"] + rotation @ (center-np.asarray(motion.reference_point))
            axes = axes @ rotation.T
        uv = (query-center) @ axes.T
        a,b = uv.T
        r = self.radius
        gap,normal,ambiguous = _quadrant(a,b)
        gap -= r
        if self.backstop is not None:
            gap,weights,tied = _quadrant(-self.backstop-a,gap)
            ambiguous = tied | (ambiguous & (weights[:,1]!=0.))
            normal = weights[:,1,None]*normal
            normal[:,0] -= weights[:,0]
        normal = normal @ axes
        closest = query-gap[:,None]*normal
        valid = ~ambiguous
        if maximum_distance is not None:
            if not np.isfinite(maximum_distance) or maximum_distance < 0:
                raise ValueError("Expected finite nonnegative maximum distance.")
            valid &= np.abs(gap)<=maximum_distance
        return SurfaceProjection(surface_name=self.name,surface_kind="rounded_corner",query_points=query,
            closest_points=np.where(valid[:,None],closest,np.nan),normals=np.where(valid[:,None],normal,np.nan),
            signed_gaps=np.where(valid,gap,np.nan),valid=valid,
            status_codes=np.where(valid,"ok",np.where(ambiguous,"nonunique","no_candidate")),
            method="exact_faces_and_arc")


def profile_gap_form(profile, point, *, translation=(0.,0.)):
    """Lower the same fillet geometry to a signed gap under a translation."""
    components = tuple(zip(point,profile.center,translation,strict=True))
    def local(axis):
        return sum(n*(p-t-c) if n>0 else -n*(c+t-p)
                   for n,(p,c,t) in zip(axis,components) if n!=0.)
    a,b = map(local, profile.outward_axes)
    return rounded_corner_gap_form(a,b,profile.radius,first_axis_backstop=profile.backstop)


def rounded_corner_gap_form(a, b, radius, *, first_axis_backstop=None):
    """UFL signed distance in outward-axis coordinates, with optional end face.

    The end face closes the tool at a = -backstop, perpendicular to the
    first axis. It meets the flat face b = radius in a sharp corner.
    Only use the profile along the physical extent of its extruded faces.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite radius.")

    if first_axis_backstop is not None and (
            not np.isfinite(first_axis_backstop) or first_axis_backstop <= 0):
        raise ValueError("Expected a positive finite backstop distance.")
    return _corner_distance(a, b, radius, first_axis_backstop)


def _corner_distance(a, b, radius, first_axis_backstop):
    """Shared differentiable distance for validated numeric and live tool data."""
    import ufl

    def quadrant_distance(x, y):
        # Evaluate sqrt only on the exterior branch. A Newton tangent on
        # a flat face must never differentiate sqrt(0) on the unused branch.
        xx, yy = ufl.max_value(x, 0), ufl.max_value(y, 0)
        high = ufl.max_value(x, y)
        return ufl.conditional(ufl.gt(high, 0), ufl.sqrt(xx*xx + yy*yy), high)

    gap = quadrant_distance(a, b) - radius
    if first_axis_backstop is None:
        return gap
    return quadrant_distance(-first_axis_backstop-a, gap)


def rounded_corner_gap(points, *, center, outward_axes, radius):
    """Exterior-positive distance and normal in the supplied profile plane.

    Axes are the outward normals of the two straight faces. Their positive
    quadrant contains the circular arc. No finite face ends are modeled.
    """
    record = RoundedCorner(center,outward_axes,radius).project(points)
    if not record.all_valid:
        raise ValueError("Normal is not unique on the interior bisector.")
    return record.signed_gaps,record.normals


def project_rounded_corner(points, *, center, outward_axes, radius, name):
    """Return the ordinary projection contract used by normal and friction laws."""
    from .rigid import SurfaceProjection
    points = np.asarray(points,float)
    gap,n = rounded_corner_gap(points,center=center,outward_axes=outward_axes,radius=radius)
    return SurfaceProjection(surface_name=name,surface_kind="planar_rounded_corner",
        query_points=points,closest_points=points-gap[:,None]*n,normals=n,signed_gaps=gap,
        valid=np.ones(len(gap),bool),status_codes=np.full(len(gap),"ok"),
        method="exact_tangent_faces_and_circular_fillet")
