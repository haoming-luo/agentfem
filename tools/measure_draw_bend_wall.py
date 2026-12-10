"""Measure a released half-strip with Fig. 12b of Flores & Oñate (2006).

Report the ordered flange on the existing material window; it is not the
paper's D-E-F construction. Do not infer a radius for a straight sidewall.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

if __package__:
    from .measure_unloaded_flange import measure_draw_bend_edges
else:
    from measure_unloaded_flange import measure_draw_bend_edges


def measure_wall(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Expected an ordered finite x,z half-strip in mm.")
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.any(lengths <= 0):
        raise ValueError("Adjacent stations must be distinct.")
    s = np.r_[0.0, np.cumsum(lengths)]

    def point(station):
        return np.array([np.interp(station, s, v) for v in p.T])

    def crossing(fn, start):
        lo = start
        for hi in s[s > start]:
            if fn(hi) >= 0:
                return brentq(fn, lo, hi)
            lo = hi
        raise ValueError("Wall does not span the specified measurement stations.")

    sa = crossing(lambda u: point(u)[1] - p[0, 1] - 15.0, 0.0)
    a = point(sa)
    sb = crossing(lambda u: np.linalg.norm(point(u) - a) - 35.0, sa)
    b = point(sb)
    sc = brentq(
        lambda u: np.linalg.norm(point(u) - a) - np.linalg.norm(point(u) - b), sa, sb
    )
    c = point(sc)
    cross = np.linalg.det(np.stack([b - a, c - a]))
    diameter_factor = (
        np.linalg.norm(b - a) * np.linalg.norm(c - a) * np.linalg.norm(b - c)
    )
    # Ordered A -> C -> B: positive curvature means counterclockwise.
    curvature = -2.0 * cross / diameter_factor
    wall = float(np.degrees(np.arctan2((b - a)[1], (b - a)[0])))
    return {
        "theta1_deg": 180.0 - wall,
        "wall_chord_angle_deg": wall,
        "signed_curvature_per_mm": float(curvature),
        "radius_mm": None if abs(curvature) < 1e-12 else float(1 / abs(curvature)),
        "A_xz_mm": a.tolist(),
        "B_xz_mm": b.tolist(),
        "C_xz_mm": c.tolist(),
    }


def measures(data):
    flange = measure_draw_bend_edges(data)
    out = {}
    for y in (0.0, 5.0):
        edge = np.sort(data[np.isclose(data["reference_y"], y)], order="reference_x")
        wall = measure_wall(np.column_stack((edge["x"], edge["z"])))
        phi = flange[f"edge_{y:g}_window_130_165"]["ordered_angle_deg"]
        out[f"edge_{y:g}"] = {
            **wall,
            "outer_flange_deg": phi,
            "inner_window_flange_deg": flange[f"edge_{y:g}_window_135_160"][
                "ordered_angle_deg"
            ],
            "theta2_frozen_flange_deg": wall["theta1_deg"] + phi,
        }
    return out


def benchmark_gate(rows):
    # Right half, material-ordered: official Figure 6 descends outwards.
    # The physical spread is not a tolerance on a commercial solver.
    if set(rows) != {"edge_0", "edge_5"}:
        raise ValueError("The draw-bend comparison needs both width edges.")
    angles = [rows[k]["outer_flange_deg"] for k in ("edge_0", "edge_5")]
    windows = angles + [
        rows[k]["inner_window_flange_deg"] for k in ("edge_0", "edge_5")
    ]
    return {
        "right_flange_in_experimental_envelope": all(
            -23.0 <= a <= -9.0 for a in windows
        ),
        "signed_error_vs_standard_deg": [float(a + 17.1) for a in angles],
        "experimental_interval_deg": [-23.0, -9.0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--check-experiment", action="store_true")
    args = parser.parse_args()
    data = np.genfromtxt(args.profile, delimiter=",", names=True)
    result = measures(data)
    gate = benchmark_gate(result)
    print(json.dumps({"edges": result, "comparison": gate}, indent=2, allow_nan=False))
    if args.check_experiment and not gate["right_flange_in_experimental_envelope"]:
        raise SystemExit(1)
