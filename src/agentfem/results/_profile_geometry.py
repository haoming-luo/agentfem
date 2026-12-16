# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Ordered planar polyline measurements."""

import numpy as np


def profile_orientation(points):
    """Signed and unsigned line angles in degrees to horizontal, weighted by profile arc length."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Select at least two finite x,z points.")
    edges = np.diff(p, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Each adjacent pair must define a nonzero segment.")
    w = lengths / lengths.sum()
    mid = (p[1:] + p[:-1]) / 2
    centered = mid - w @ mid
    cov = centered.T @ (w[:, None] * centered) + edges.T @ (w[:, None] * edges) / 12
    val, vec = np.linalg.eigh(cov)
    if val[1] - val[0] <= 1e-12 * val[1]:
        raise ValueError("The selected profile has no unique line direction.")
    direction = vec[:, 1]
    if direction @ (p[-1] - p[0]) < 0:
        direction = -direction
    x, z = abs(direction)
    return {
        "angle_to_horizontal_deg": float(np.degrees(np.arctan2(z, x))),
        "ordered_angle_deg": float(np.degrees(np.arctan2(direction[1], direction[0]))),
        "rms_distance_in_coordinate_units": float(np.sqrt(max(0.0, val[0]))),
        "point_count": len(p),
    }
