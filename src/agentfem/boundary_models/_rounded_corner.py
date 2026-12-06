# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local 2D circular fillet tangent to two semi-infinite orthogonal faces."""

import numpy as np


def rounded_corner_gap_form(a, b, radius, *, first_axis_backstop=None):
    """UFL signed distance in outward-axis coordinates, with optional end face.

    The end face closes the tool at a = -backstop, perpendicular to the
    first axis. It meets the flat face b = radius in a sharp corner.
    Only use the profile along the physical extent of its extruded faces.
    """
    import ufl
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a positive finite radius.")

    def quadrant_distance(x, y):
        # Evaluate sqrt only on the exterior branch. A Newton tangent on
        # a flat face must never differentiate sqrt(0) on the unused branch.
        xx, yy = ufl.max_value(x, 0), ufl.max_value(y, 0)
        high = ufl.max_value(x, y)
        return ufl.conditional(ufl.gt(high, 0), ufl.sqrt(xx*xx + yy*yy), high)

    gap = quadrant_distance(a, b) - radius
    if first_axis_backstop is None:
        return gap
    if not np.isfinite(first_axis_backstop) or first_axis_backstop <= 0:
        raise ValueError("Expected a positive finite backstop distance.")
    return quadrant_distance(-first_axis_backstop-a, gap)


def rounded_corner_gap(points, *, center, outward_axes, radius):
    """Exterior-positive distance and normal in the supplied profile plane.

    Axes are the outward normals of the two straight faces. Their positive
    quadrant contains the circular arc. No finite face ends are modeled.
    """
    p, c, basis = (np.asarray(v, float) for v in (points, center, outward_axes))
    if (p.ndim != 2 or p.shape[1] != 2 or c.shape != (2,) or basis.shape != (2,2)
            or not all(np.isfinite(v).all() for v in (p,c,basis))
            or not np.allclose(basis@basis.T,np.eye(2),rtol=0,atol=1e-12)
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Expected finite planar points, orthonormal axes and a positive radius.")
    local = (p-c)@basis.T
    positive = np.maximum(local,0.)
    radial = np.linalg.norm(positive,axis=1)
    arc = radial > 0
    if np.any(~arc & (local[:,0]==local[:,1])):
        raise ValueError("Normal is not unique on the interior bisector.")
    n = np.eye(2)[np.argmax(local,axis=1)]
    n[arc] = positive[arc]/radial[arc,None]
    return radial + np.minimum(np.max(local,axis=1),0.) - radius, n@basis


def project_rounded_corner(points, *, center, outward_axes, radius, name):
    """Return the ordinary projection contract used by normal and friction laws."""
    from .rigid import SurfaceProjection
    points = np.asarray(points,float)
    gap,n = rounded_corner_gap(points,center=center,outward_axes=outward_axes,radius=radius)
    return SurfaceProjection(surface_name=name,surface_kind="planar_rounded_corner",
        query_points=points,closest_points=points-gap[:,None]*n,normals=n,signed_gaps=gap,
        valid=np.ones(len(gap),bool),status_codes=np.full(len(gap),"ok"),
        method="exact_tangent_faces_and_circular_fillet")
