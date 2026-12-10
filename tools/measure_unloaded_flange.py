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
    direction = vec[:, 1]
    if direction @ (p[-1] - p[0]) < 0:
        direction = -direction
    x,z = abs(direction)
    return {"angle_to_horizontal_deg": float(np.degrees(np.arctan2(z,x))),
            "ordered_angle_deg": float(np.degrees(np.arctan2(direction[1],direction[0]))),
            "rms_distance_in_coordinate_units": float(np.sqrt(max(0.,val[0]))),
            "point_count": len(p)}


def measure_draw_bend_edges(data):
    """Use preregistered material coordinates, not a window picked on the released shape."""
    result = {}
    for y in (0.,5.):
        edge = data[np.isclose(data["reference_y"],y,rtol=0,atol=1e-9)]
        edge = np.sort(edge,order="reference_x")
        for lo,hi in ((130.,165.),(135.,160.)):
            pick = edge[(edge["reference_x"] >= lo-1e-9) & (edge["reference_x"] <= hi+1e-9)]
            ref = pick["reference_x"]
            if (len(ref)<5 or not np.isclose(ref[0],lo) or not np.isclose(ref[-1],hi)
                    or np.any(np.diff(ref)<=0)):
                raise ValueError("Released edge does not span the frozen measurement window in material order.")
            result[f"edge_{y:g}_window_{lo:g}_{hi:g}"] = measure(np.column_stack((pick["x"],pick["z"])))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Selected ordered flange stations, columns x,z")
    parser.add_argument("--draw-bend-edges",action="store_true",
                        help="Measure both frozen windows on both edges of the full released draw-bend profile.")
    args = parser.parse_args()
    data = np.genfromtxt(args.csv, delimiter=",", names=True, ndmin=1)
    print(json.dumps(measure_draw_bend_edges(data) if args.draw_bend_edges else
                     measure(np.column_stack((data["x"], data["z"]))), indent=2))
