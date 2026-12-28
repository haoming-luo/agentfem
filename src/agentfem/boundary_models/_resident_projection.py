# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-size FP64 triangle and cyclic Q1 projections for resident contact.

Only array operations on the selected backend. A Newton iterate proposes a
point on a bilinear patch. Stationarity and a *global* distance bound decide
whether it may be used. Failed certificates never imply separation.
"""

import numpy as np

from ._triangle_arrays import dot, plane_projection

_EPS = np.finfo(float).eps


def _cross(xp, a, b):
    return np.cross(a, b) if xp is np else xp.linalg.cross(a, b)


def _unit(xp, vector):
    norm2 = dot(vector, vector)
    return vector / xp.sqrt(xp.where(norm2 > 0., norm2, 1.))[..., None]


def _tangents(xp, face):
    """One tangent pair per triangle or four corner pairs per bilinear face."""
    if face.shape[-2] == 3:
        b = face[..., 1, :] - face[..., 0, :]
        c = face[..., -1, :] - face[..., 0, :]
        return b[..., None, :], c[..., None, :]
    # Cross products of cyclic outgoing and negated incoming edges are
    # the four corner normals. Interpolation of normals is affine in u,v.
    edges = xp.roll(face, -1, -2) - face
    return edges, -xp.roll(edges, 1, -2)


def chart_bounds(xp, face, old=None):
    """Regular orientation and an optional bilinear tangent-departure bound."""
    u, v = _tangents(xp, face)
    normals = _cross(xp, u, v)
    axis = _unit(xp, normals.sum(axis=-2, keepdims=True))
    scale = xp.amax(dot(u, u) + dot(v, v), axis=-1)
    area = xp.amin(dot(normals, axis), axis=-1)
    if old is not None:
        a, b = _tangents(xp, old)
        scale = xp.maximum(scale, xp.amax(dot(a, a) + dot(b, b), axis=-1))
        # Quadratic Bernstein coefficients of the normal in time. A common
        # strictly positive component excludes transient collapse as well.
        middle = .5 * (_cross(xp, a, v) + _cross(xp, u, b))
        for control in (_cross(xp, a, b), middle):
            area = xp.minimum(area, xp.amin(dot(control, axis), axis=-1))
    regular = area > (1024 * _EPS) * scale
    if old is None or face.shape[-2] == 3:
        return regular, None

    # For either Q1 endpoint, every chord equals J(midpoint) h. The
    # smallest singular value of J is at least area/sqrt(scale), since
    # its column cross product is affine and its squared norm convex.
    # The exact departure from the starting tangent plane is n.d*h_u*h_v
    # where d is the mixed derivative (negated sum of opposite edges).
    # Bound it by a coefficient times the squared physical chord length.
    d0, d1 = a[..., 0, :] + a[..., 2, :], u[..., 0, :] + u[..., 2, :]
    twist = xp.sqrt(xp.maximum(dot(d0, d0), dot(d1, d1)))
    inverse = xp.sqrt(scale) / xp.where(regular, area, 1.)
    return regular, .5 * twist * inverse**2


def regular(xp, face, old=None):
    """Require one regular orientation over the patch and linear time path."""
    return chart_bounds(xp, face, old)[0]


def _boundary_weights(xp, point, face):
    """All edges, including the two endpoints of each closed segment."""
    edge = xp.roll(face, -1, -2) - face
    length2 = dot(edge, edge)
    delta = point[..., None, :] - face
    t = (dot(delta, edge) / xp.where(length2 > 0., length2, 1.)).clip(0., 1.)
    residual = delta - t[..., None] * edge
    distance2 = dot(residual, residual)
    nearest = distance2 == xp.amin(distance2, axis=-1, keepdims=True)
    first = nearest & (nearest.cumsum(axis=-1) == 1)
    weights = first * (1. - t) + xp.roll(first * t, 1, -1)
    return weights, xp.sqrt(xp.amax(dot(delta, delta), axis=-1))


def _bilinear(xp, q, b, c, d):
    """Proposal only. No acceptance based on the number of iterations."""
    u = v = xp.full_like(b[..., 0], .5)
    for _ in range(8):
        s, t = b + v[..., None] * d, c + u[..., None] * d
        r = q - u[..., None] * s - v[..., None] * c
        ss, tt, st = dot(s, s), dot(t, t), dot(s, t) - dot(r, d)
        det = ss * tt - st * st
        safe = xp.where(det > 0., det, 1.)
        rs, rt = dot(r, s), dot(r, t)
        u = (u + (tt * rs - st * rt) / safe).clip(0., 1.)
        v = (v + (ss * rt - st * rs) / safe).clip(0., 1.)
    return xp.stack(((1.-u)*(1.-v), u*(1.-v), u*v, (1.-u)*v), -1)


def _curvature(xp, s, t, d, u, v, rd, normal):
    """Lower bound for every feasible displacement from a Q1 proposal.

    For r = projection - query, h in parent coordinates and J evaluated at
    the *midpoint* of a chord, the exact squared-distance difference is
    2 r.J(start) h + |J h|² + 2(r.d) h_u h_v. Bound the smallest eigenvalue
    of the quadratic part by determinant / trace. J_u x J_v is affine,
    J_u.J_v bilinear, and the trace convex on the midpoint rectangle.
    """
    a, b = s - (.5*v)[..., None] * d, t - (.5*u)[..., None] * d
    e, f = a + .5*d, b + .5*d
    first, second = xp.stack((a, a, e, e), -2), xp.stack((b, f, b, f), -2)
    area = xp.amin(dot(_cross(xp, first, second), normal[..., None, :]), axis=-1)
    mixed = xp.amax((2*rd)[..., None] * dot(first, second), axis=-1)
    trace = xp.amax(dot(first, first) + dot(second, second), axis=-1)
    det = area.clip(0., None)**2 - mixed - rd**2
    return det / xp.where(trace > 0., trace, 1.)


def project(xp, point, face):
    """Closest point proposal and certificate for each query/candidate."""
    a, b, c = face[..., 0, :], face[..., 1, :], face[..., -1, :]
    q, b, c = point - a, b - a, c - a
    quad = face.shape[-2] == 4
    if quad:
        d = (face[..., 2, :] - a) - b - c
        weights = _bilinear(xp, q, b, c, d)
    else:
        weights = plane_projection(xp, point, face)[0]
    boundary, scale = _boundary_weights(xp, point, face)
    weights = xp.where((weights > 0.).all(axis=-1, keepdims=True), weights, boundary)
    if quad:
        u, v = weights[..., 1] + weights[..., 2], weights[..., 2] + weights[..., 3]
        s, t = b + v[..., None] * d, c + u[..., None] * d
        residual = u[..., None]*s + v[..., None]*c - q
    else:
        s, t = b, c
        residual = weights[..., 1:2]*s + weights[..., 2:3]*t - q
    n = _cross(xp, s, t)
    normal = _unit(xp, n)
    trace = dot(s, s) + dot(t, t)
    gs, gt = dot(residual, s), dot(residual, t)
    if quad:
        mu = _curvature(xp, s, t, d, u, v, dot(residual, d), normal)
        gradient = xp.stack((xp.zeros_like(gs), gs, gs+gt, gt), -1)
    else:
        mu = dot(n, n) / xp.where(trace > 0., trace, 1.)
        gradient = xp.stack((xp.zeros_like(gs), gs, gt), -1)

    # The linear objective must attain its minimum at every occupied
    # corner (simplex or square). This checks the constrained first-order
    # conditions even for points arbitrarily close to an edge or a vertex.
    # The feasible directional derivative error is at most sqrt(2)*error.
    # Completing the square against mu*|h|² therefore bounds the distance
    # uncertainty by sqrt(2)*pad. Include every corner in the rounding scale.
    high = xp.amax(xp.where(weights > 0., gradient, -float("inf")), axis=-1)
    error = high - xp.amin(gradient, axis=-1)
    distance = xp.sqrt(dot(residual, residual))
    pad = (256 * _EPS) * scale
    certified = ((mu > (4096 * _EPS) * trace) & xp.isfinite(mu)
                 & (error <= pad * xp.sqrt(mu.clip(0., None)))
                 & xp.isfinite(distance) & (weights.sum(axis=-1) > .5))
    gap = -dot(residual, normal)
    tangent = residual + gap[..., None] * normal
    aligned = dot(tangent, tangent) <= pad**2
    return weights, normal, distance, gap, aligned, pad, certified
