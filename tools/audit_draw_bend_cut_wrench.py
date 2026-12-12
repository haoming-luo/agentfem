"""Rebuild the tool wrench on the free side of an axial material cut.

This uses only the saved P2 geometry, tool locations and committed shear;
no internal stress or measured angle is used to compute the external wrench.
Moments about global +Y in N mm. Forces are those on the sheet.
"""

from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np


def corner(a, b):
    aa, bb = np.maximum(a, 0.0), np.maximum(b, 0.0)
    rr = np.hypot(aa, bb)
    gap = rr + np.minimum(np.maximum(a, b), 0.0)
    na = np.divide(aa, rr, out=(a > b).astype(float), where=rr > 0)
    nb = np.divide(bb, rr, out=(b >= a).astype(float), where=rr > 0)
    return gap, na, nb


def normals(x, z, h, stroke):
    die, dx, dz = corner(31.0 - x, z + 5.39)
    pu, px, pz = corner(x - 20.0, 6.0 - stroke - z)
    ho, hx, hz = corner(x - 81.0, 5.39 - h - z)
    g, a, b = corner(31.0 - x, ho - 5.0)
    return [(die - 5.0, -dx, dz), (pu - 5.0, px, -pz), (g, -a + b * hx, -b * hz)]


def wrench(x, z, fx, fz, weight, origin):
    return np.array(
        [
            weight @ fx,
            weight @ fz,
            weight @ ((z - origin[1]) * fx - (x - origin[0]) * fz),
        ]
    )


def measure(path, cut, mapping=None):
    if __package__:
        from .audit_draw_bend_contact import read
    else:
        from audit_draw_bend_contact import read

    _, mapping, state = read(path, mapping, None)
    ids, basis, xy, area, rules = mapping
    s, x, z, _ = state
    X = (xy[ids, 0] @ basis.T).ravel()
    wt = (area[:, None] * rules[0][1]).ravel()
    with np.load(path / "tools.npz") as f:
        h = float(f["last_down"][2])
        tau = f["shear"]
    doc = json.loads((path / "shell.json").read_text())
    with np.load(path / doc["bundle"]["record"]["path"]) as f:
        k, u = f["field_0_coordinates"], f["field_0_values"].ravel()
    # Mean line position on the cut, using Simpson along the width.
    mask = np.isclose(xy[:, 0], cut)
    if sorted(xy[mask, 1].tolist()) != [0.0, 2.5, 5.0]:
        raise ValueError("Select a complete original cell edge.")
    iy = np.argsort(xy[mask, 1])
    pos = [u[(k[:, 3] == 0) & (k[:, 4] == c)][mask][iy] for c in (0, 2)]
    origin = np.array([cut, 0.0]) + np.asarray(pos) @ np.array([1.0, 4.0, 1.0]) / 6.0
    keep = X > cut
    row = {"stroke_mm": s, "material_cut_mm": cut}
    total = np.zeros(3)
    for name, (gap, nx, nz), shear in zip(
        ("die", "punch", "holder"), normals(x, z, h, s), tau, strict=True
    ):
        v = np.maximum(1.0 - gap / 0.39, 0.0)
        p = 5.0 / np.expm1(1.0) * v * np.expm1(v)
        if np.any(abs(shear) > 0.144 * p + 1.0e-7):
            raise ValueError("Pressure and stored Coulomb cap disagree.")
        for kind, fx, fz in [
            ("pressure", p * nx, p * nz),
            ("friction", -shear * nz, shear * nx),
        ]:
            v = wrench(x[keep], z[keep], fx[keep], fz[keep], wt[keep], origin)
            row[name + "_" + kind + "_My_Nmm"] = float(v[2])
            total += v
    row.update(zip(("outboard_Fx_N", "outboard_Fz_N", "outboard_My_Nmm"), total))
    return row, mapping


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cut", type=float, nargs="+", required=True)
    p.add_argument("--stroke", type=float, nargs="+", required=True)
    a = p.parse_args()
    mapping = writer = None
    for s in a.stroke:
        for cut in a.cut:
            row, mapping = measure(a.root / f"stroke-{s:g}", cut, mapping)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
