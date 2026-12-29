# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""FP64 projection of points onto triangle planes with arbitrary batch axes."""

import numpy as np


def dot(a, b):
    if isinstance(a, np.ndarray):
        return np.einsum("...i,...i->...", a, b)
    return (a * b).sum(axis=-1)


def plane_projection(xp, x, triangles):
    a, b, c = (triangles[..., i, :] for i in range(3))
    ab, ac = b - a, c - a
    cross = np.cross if xp is np else xp.linalg.cross
    n = cross(ab, ac)
    den = dot(n, n)
    # The caller checks the actual area before accepting a projection.
    safe = xp.where(den > 0., den, 1.)
    v = dot(cross(x - a, ac), n) / safe
    w = dot(cross(ab, x - a), n) / safe
    bary = xp.stack((1. - v - w, v, w), -1)
    return bary, n, den
