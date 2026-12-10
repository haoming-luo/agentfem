"""Change of die-arc wrench if saved tractions act at the lower face, not midsurface."""

import argparse
import json
from pathlib import Path

import basix
import numpy as np
from scipy.spatial import cKDTree
from audit_draw_bend_contact import read


def measure(path):
    _, mapping, (_, x, z, shear) = read(path, None, None)
    ids, _, xy, twice_area, _ = mapping
    doc = json.loads((path / "shell.json").read_text())
    with np.load(path / doc["bundle"]["record"]["path"]) as bundle:
        keys = bundle["field_0_coordinates"]
        pick = (keys[:, 3] == 1) & (keys[:, 4] == 1)
        coords = keys[pick, :2] * (175.0 / keys[:, 0].max())
        angles = bundle["field_0_values"][pick, 0]
    # CR shape function opposite vertex i is 1 - 2 * barycentric_i.
    vertices = xy[ids[:, :3]]
    opposite = (vertices[:, [1, 2, 0]] + vertices[:, [2, 0, 1]]) / 2
    dist, idx = cKDTree(coords).query(opposite)
    if dist.max() > 1e-6:
        raise ValueError("Cannot match saved edge rotations.")
    q, w = basix.make_quadrature(basix.CellType.triangle, 4)
    bary = np.column_stack((1 - q.sum(axis=1), q))
    theta = (angles[idx] @ (1 - 2 * bary).T).ravel()
    a, b = 31 - x, z + 5.39
    r = np.hypot(a, b)
    arc = (a > 0) & (b > 0) & (r < 5.39)
    nx, nz = -a[arc] / r[arc], b[arc] / r[arc]
    arg = 1 - (r[arc] - 5) / 0.39
    p = 5.0 * arg * np.expm1(arg) / np.expm1(1.0)
    # Lower-face offset, no change to the saved normal, shear, area or pose.
    dx, dz = -0.39 * np.sin(theta[arc]), -0.39 * np.cos(theta[arc])
    weights = (twice_area[:, None] * w).ravel()[arc]
    mn = weights @ (p * (dz * nx - dx * nz))
    mt = weights @ (-shear[arc] * (dz * nz + dx * nx))
    return dict(
        stroke_mm=float(path.name[7:]),
        samples=int(arc.sum()),
        die_arc_normal_offset_Nmm=float(mn),
        die_arc_friction_offset_Nmm=float(mt),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoints", nargs="+", type=Path)
    for p in cli.parse_args().checkpoints:
        print(json.dumps(measure(p)))
