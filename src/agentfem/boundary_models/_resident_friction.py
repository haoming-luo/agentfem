# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""History-free regularized sliding, work and equilibrated traction transfer."""

import numpy as np

from ._resident_projection import _cross, _unit
from ._triangle_arrays import dot


def parameters(item):
    friction = item.get("friction", 0.)
    speed = item.get("slip_speed")
    if (np.ndim(friction) or np.asarray(friction).dtype.kind not in "iuf"
            or not np.isfinite(float(friction)) or float(friction) < 0.):
        raise ValueError("Contact friction must be a finite nonnegative coefficient.")
    if not friction:
        if speed is not None:
            raise ValueError("A slip_speed requires positive friction.")
        return 0., None
    if (np.ndim(speed) or np.asarray(speed).dtype.kind not in "iuf"
            or not np.isfinite(float(speed)) or float(speed) <= 0.):
        raise ValueError("Positive friction requires a positive finite slip_speed.")
    return float(friction), float(speed)


def add_bound(bound, query, incidence, coefficient, speed, stiffness, distance):
    """Frozen geometry bound for the regularized velocity derivative.

    ||B||² <= 1 + sum N_i² + g² sum |grad N_i|² <= 3 under the arm
    guard below. The derivative of tanh sliding is bounded by mu*p/v0.
    Accumulate once per query and potential node, even on shared edges.
    """
    value = 3 * coefficient * stiffness * distance / speed
    bound[query] += value
    nodes = incidence[len(query):].reshape(len(query), -1)
    keys = nodes + len(bound)*np.arange(len(query), dtype=np.int64)[:, None]
    rows, primary = np.divmod(np.unique(keys), len(bound))
    np.add.at(bound, primary, value[rows])


def _derivatives(xp, w):
    if w.shape[1] == 3:
        one, zero = xp.ones_like(w[:, 0]), xp.zeros_like(w[:, 0])
        return xp.stack((-one, one, zero), 1), xp.stack((-one, zero, one), 1)
    u, v = w[:, 1]+w[:, 2], w[:, 2]+w[:, 3]
    return xp.stack((v-1., 1.-v, v, -v), 1), xp.stack((u-1., -u, u, 1.-u), 1)


def _chart(xp, point, faces, selected, w, du, dv):
    # Use the CURRENT material label at both times. Subtract one anchor
    # first to avoid introducing a coordinate-origin dependence.
    panel = xp.where(selected[..., None, None], faces, 0.).sum(axis=1)
    edges = panel - panel[:, :1]
    r = point[:, 0] - panel[:, 0] - (w[..., None] * edges).sum(axis=1)
    s, t = ((coeff[..., None] * edges).sum(axis=1) for coeff in (du, dv))
    first = _unit(xp, s)
    second = _cross(xp, _unit(xp, _cross(xp, s, t)), first)
    # Triangular representation J = [e1 e2] [[a,b],[0,c]].
    a, b, c = dot(s, first), dot(t, first), dot(t, second)
    return first, second, a, b, c, dot(r, first), dot(r, second)


def sliding(xp, x, old_x, face, old_face, weights, normal, gaps, pressure, mu, length):
    """Use the surface polar rotation to express slip in the end tangent plane.

    The returned traction is the physical secondary force. Its work is
    measured against the co-rotated slip increment. A normal force couple
    on the primary nodes exactly cancels the moment due to the finite gap.
    """
    selected = weights.sum(axis=-1) > .5
    w = weights.sum(axis=1)
    du, dv = _derivatives(xp, w)
    e, f, a, b, c, x1, y1 = _chart(xp, x, face, selected, w, du, dv)
    _, _, a0, b0, c0, x0, y0 = _chart(xp, old_x, old_face, selected, w, du, dv)
    # Polar rotation of J_new J_old^(-1) in the two tangent frames.
    # Common positive determinant factors cancel in the normalization.
    cos, sin = a*c0 + c*a0, a*b0 - b*a0
    scale = xp.sqrt(cos*cos + sin*sin)
    safe = xp.where(scale > 0., scale, 1.)
    dx = x1 - (cos*x0 - sin*y0) / safe
    dy = y1 - (sin*x0 + cos*y0) / safe
    active = pressure > 0.
    slip = xp.where(active[:, None], dx[:, None]*e + dy[:, None]*f, 0.)
    norm = xp.sqrt(dot(slip, slip))
    magnitude = mu * pressure * xp.tanh(norm / length)
    force = -magnitude[:, None] * (slip / xp.where(norm > 0., norm, 1.)[:, None])
    dissipated = magnitude * norm

    # grad N_i = alpha_i e + beta_i f. The primary residual is
    # N_i Ft - g (grad N_i . Ft) n. Its correction has zero resultant
    # and moment g n x Ft, cancelling the secondary residual's arm.
    alpha = du / xp.where(a > 0., a, 1.)[:, None]
    beta = (dv - b[:, None]*alpha) / xp.where(c > 0., c, 1.)[:, None]
    rate = alpha * dot(force, e)[:, None] + beta * dot(force, f)[:, None]
    couple = (-gaps[:, None] * rate)[..., None] * normal[:, None, :]
    arm2 = gaps**2 * (alpha*alpha + beta*beta).sum(axis=1)
    valid = ((scale > 0.) & (a > 0.) & (c > 0.) & (a0 > 0.) & (c0 > 0.) & (arm2 <= 1.))
    ok = (~active | valid).all() & xp.isfinite(dissipated).all() & xp.isfinite(couple).all()
    return force, slip, dissipated, xp.where(selected[..., None, None], couple[:, None], 0.), ok
