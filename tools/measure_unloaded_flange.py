"""Measure one straight flange from ordered, unloaded x,z coordinates (CSV).

Select the same physical stations before comparing meshes. No target angle is
an input. Coordinates must be current positions, not displacements.
"""
import argparse
import json

import numpy as np


def measure(points):
    """Unoriented line angle to horizontal, weighted by profile arc length."""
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
    cov = centered.T @ (w[:, None]*centered) + edges.T @ (w[:, None]*edges) / 12
    val, vec = np.linalg.eigh(cov)
    if val[1]-val[0] <= 1e-12*val[1]:
        raise ValueError("The selected profile has no unique line direction.")
    x,z = abs(vec[:, 1])
    return {"angle_to_horizontal_deg": float(np.degrees(np.arctan2(z,x))),
            "rms_distance_in_coordinate_units": float(np.sqrt(max(0.,val[0]))),
            "point_count": len(p)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Selected ordered flange stations, columns x,z")
    args = parser.parse_args()
    data = np.genfromtxt(args.csv, delimiter=",", names=True, ndmin=1)
    print(json.dumps(measure(np.column_stack((data["x"], data["z"]))), indent=2))
