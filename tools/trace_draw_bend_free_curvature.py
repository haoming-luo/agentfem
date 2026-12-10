"""Follow one material interval as it bends, straightens and leaves the die."""

import argparse
import csv
import sys

from pathlib import Path

import numpy as np

if __package__:
    from .audit_draw_bend_free_section import section_diagnostics
else:
    from audit_draw_bend_free_section import section_diagnostics


def trace(roots, intervals):
    paths = {float(f.name[7:]): f for root in roots for f in root.glob("stroke-*")}
    identity = None
    for s, path in sorted(paths.items()):
        edge, q, b, _, xz, key, director = section_diagnostics(path)
        if identity is not None and key != identity:
            raise ValueError("Do not mix two forming histories.")
        identity = key
        for lo, hi in intervals:
            overlap = np.maximum(
                0, np.minimum(edge[1:], hi) - np.maximum(edge[:-1], lo)
            )
            if not np.isclose(overlap.sum(), hi - lo) or np.any(
                (overlap > 1e-7) & (overlap < np.diff(edge) - 1e-7)
            ):
                raise ValueError("Use material intervals aligned with cell boundaries.")
            w = overlap / overlap.sum()
            x, z = w @ xz
            punch_face = xz + 0.39 * director
            die_face = xz - 0.39 * director
            inside = np.all(
                (punch_face[overlap > 1e-7, 1] >= 6.0 - s)
                & (die_face[overlap > 1e-7, 1] <= -5.39)
            )
            yield dict(
                stroke_mm=s,
                lo_mm=lo,
                hi_mm=hi,
                edge_x_mm=x,
                edge_z_mm=z,
                punch_face_clearance_mm=(
                    float(w @ (punch_face[:, 0] - 25.0)) if inside else None
                ),
                die_face_clearance_mm=(
                    float(w @ (26.0 - die_face[:, 0])) if inside else None
                ),
                curvature_loaded_per_ref_mm=float(w @ (-b.reshape(-1, 6).mean(axis=1))),
                curvature_free_per_ref_mm=float(
                    w @ (-q[..., 1].reshape(-1, 6).mean(axis=1))
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--interval", nargs=2, type=float, action="append", required=True)
    args = p.parse_args()
    writer = None
    for row in trace(args.roots, args.interval):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
