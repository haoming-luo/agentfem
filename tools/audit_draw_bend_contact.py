"""Read-only reconstruction of the frozen serial draw-bend die contact history."""

import argparse
import csv
import json
import sys
from pathlib import Path

import basix
import numpy as np
import ufl
from basix.ufl import element
from mpi4py import MPI

from agentfem import mesh
if __package__:
    from .audit_draw_bend_section import audit
else:
    from audit_draw_bend_section import audit


def read(path, mapping, prev):
    doc = json.loads((path / "shell.json").read_text())
    with np.load(path / doc["bundle"]["record"]["path"]) as a:
        k = a["field_0_coordinates"]
        u = a["field_0_values"][:, 0]
    k0 = k[(k[:, 3] == 0) & (k[:, 4] == 0)]
    xy = np.round(k0[:, :2] * 175.0 / k0[:, 0].max(), 6)
    ref = np.sort(xy[xy[:, 1] == 0, 0])[::2]
    if mapping is None:
        vertices = np.array([(x, y, 0.0) for x in ref for y in (0.0, 5.0)])
        cells = np.array(
            [
                c
                for i in range(0, len(vertices) - 2, 2)
                for c in ((i, i + 2, i + 1), (i + 1, i + 2, i + 3))
            ]
        )
        domain = mesh.from_arrays(
            cells=cells,
            coordinates=vertices,
            coordinate_element=ufl.Mesh(element("Lagrange", "triangle", 1, shape=(3,))),
            comm=MPI.COMM_SELF,
        )
        v = domain.geometry.x[domain.geometry.dofmaps[0]][:, :, :2]
        nodes = np.concatenate((v, (v + v[:, [1, 2, 0], :]) / 2), axis=1)
        index = {tuple(a): i for i, a in enumerate(xy)}
        ids = np.array([[index[tuple(a)] for a in cell] for cell in nodes])
        q, _ = basix.make_quadrature(basix.CellType.triangle, 4)
        l = np.column_stack((1 - q.sum(axis=1), q))
        weights = np.column_stack((l * (2 * l - 1), 4 * l * l[:, [1, 2, 0]]))
        area2 = np.ptp(v[:, :, 0], axis=1) * 5
        rules = []
        for degree in (4, 16, 28):
            qp, qw = basix.make_quadrature(basix.CellType.triangle, degree)
            bary = np.column_stack((1 - qp.sum(axis=1), qp))
            rules.append(
                (
                    np.column_stack(
                        (bary * (2 * bary - 1), 4 * bary * bary[:, [1, 2, 0]])
                    ),
                    qw,
                )
            )
        mapping = (ids, weights, xy.copy(), area2, rules)
    ids, weights, frozen, area2, rules = mapping
    np.testing.assert_array_equal(frozen, xy)
    dis = []
    for c in (0, 2):
        mask = (k[:, 3] == 0) & (k[:, 4] == c)
        np.testing.assert_array_equal(k[mask, :3], k0[:, :3])
        dis.append(u[mask])
    x, z = np.stack((xy[:, 0] + dis[0], dis[1]))[:, ids] @ weights.T
    x, z = x.ravel(), z.ravel()
    a, b = 31 - x, z + 5.39
    rad = np.hypot(a.clip(0), b.clip(0))
    gap = rad + np.minimum(np.maximum(a, b), 0) - 5.0
    v = (1 - gap / 0.39).clip(0)
    pressure = 5 / np.expm1(1.0) * v * np.expm1(v)
    active = pressure > 1e-8
    arc = active & (a > 0) & (b > 0)
    phi = np.degrees(np.arctan2(a[arc], b[arc]))
    with np.load(path / "tools.npz") as t:
        np.testing.assert_array_equal(t["flat_ids"], np.flatnonzero(active & (a <= 0)))
        shear = t["shear"][0]
        if np.any(abs(shear) > 0.144 * pressure + 1e-7):
            raise ValueError(
                "Saved friction traction exceeds reconstructed Coulomb cap"
            )
        loss = float(t["friction_loss"])
    stroke = float(path.name.split("-")[1])
    slip = None
    slip_area = None
    qw_area = (area2[:, None] * rules[0][1]).ravel()
    if prev is not None and abs(stroke - prev[0] - 0.125) < 1e-8 and arc.any():
        # The die is fixed. Its oriented tangent is (b,a)/radius on the arc.
        du = ((x - prev[1]) * b + (z - prev[2]) * a)[arc] / rad[arc]
        local_slip = abs(du - (shear - prev[3])[arc] / 20.0)
        slip = float(np.max(local_slip))
        slip_area = float(qw_area[arc] @ local_slip)
    m = min(audit(path), key=lambda row: abs(row["left_mm"] - 80))["M_N"]
    active_cells = np.unique(np.flatnonzero(arc) // weights.shape[0])
    spans = np.unique(xy[ids[active_cells, :3], 0].min(axis=1))
    widths = np.ptp(xy[ids[active_cells, :3], 0], axis=1)
    # Reintegrate die normal force (not friction or the solver reaction)
    # on precisely the same saved P2 surface and reference areas.
    normal_z = []
    for basis, qw in rules:
        xx = (xy[:, 0] + dis[0])[ids] @ basis.T
        zz = dis[1][ids] @ basis.T
        aa, bb = 31 - xx, zz + 5.39
        rr = np.hypot(aa.clip(0), bb.clip(0))
        nz = np.divide(bb.clip(0), rr, out=(bb > aa).astype(float), where=rr > 0)
        arg = (1 - (rr + np.minimum(np.maximum(aa, bb), 0) - 5) / 0.39).clip(0)
        normal_z.append(
            float(area2 @ ((nz * 5 / np.expm1(1.0) * arg * np.expm1(arg)) @ qw))
        )
    out = dict(
        stroke_mm=stroke,
        draw_in_mm=-dis[0][(xy[:, 1] == 0) & (xy[:, 0] == 175)].item(),
        arc_points=int(arc.sum()),
        arc_area_mm2=float(qw_area[arc].sum()),
        arc_slip_area_mm3=slip_area,
        arc_cells=len(active_cells),
        material_intervals=len(spans),
        min_pitch_mm=widths.min() if len(widths) else None,
        max_pitch_mm=widths.max() if len(widths) else None,
        angle_min_deg=phi.min() if len(phi) else None,
        angle_max_deg=phi.max() if len(phi) else None,
        peak_arc_pressure_MPa=pressure[arc].max() if len(phi) else None,
        max_arc_slip_increment_mm=slip,
        all_tool_friction_work_Nmm=loss,
        section80_81_moment_N=m,
        die_normal_z_deg4_N=normal_z[0],
        die_normal_z_deg16_N=normal_z[1],
        die_normal_z_deg28_N=normal_z[2],
    )
    return out, mapping, (stroke, x, z, shear)


def punch_wall(path, mapping, current, previous, interval):
    """Fixed material band on the *straight* punch face; force in N, slip in mm."""
    ids, basis, xy, area2, rules = mapping
    stroke, x, z, _ = current
    qw = (area2[:, None] * rules[0][1]).ravel()
    X = (xy[ids, 0] @ basis.T).ravel()
    with np.load(path / "tools.npz") as f:
        shear = f["shear"][1].ravel()
    v = np.maximum(1 - (x - 25.0) / 0.39, 0.0)
    region = (
        (X >= interval[0])
        & (X < interval[1])
        & (z >= 6.0 - stroke)
        & (z <= -5.39)
        & (v > 0)
        & (x >= 20.0)
    )
    weight = qw[region]
    # Evaluate only on the prescribed straight segment: the continuation
    # of its plane inside the punch is not another contact surface.
    cap = 0.144 * 5.0 / np.expm1(1.0) * v[region] * np.expm1(v[region])
    tau = shear[region]
    if np.any(abs(tau) > cap + 1.0e-6):
        raise ValueError("Saved straight-wall shear exceeds the local Coulomb limit.")
    sliding = abs(tau) >= cap - 1.0e-7
    row = dict(
        stroke_mm=stroke,
        lo_mm=interval[0],
        hi_mm=interval[1],
        loaded_area_mm2=float(weight.sum()),
        normal_force_N=float(weight @ (cap / 0.144)),
        shear_force_downward_on_tool_N=float(weight @ tau),
        slip_limit_area_mm2=float(weight[sliding].sum()),
        continuous_wall_slip_area_mm3=None,
    )
    if previous is not None and np.isclose(stroke - previous[0], 0.125):
        common = region & previous[3]
        ds = -(z[common] - previous[1][common] + stroke - previous[0])
        row["continuous_wall_slip_area_mm3"] = float(
            qw[common] @ abs(ds - (shear[common] - previous[2][common]) / 20.0)
        )
    return row, (stroke, z, shear, region)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "roots", type=Path, nargs="+", help="Later roots override overlapping strokes"
    )
    p.add_argument(
        "--punch-wall",
        type=float,
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="Report straight-wall exposure and shear of one reference interval.",
    )
    args = p.parse_args()
    states = {
        float(f.name.split("-")[1]): f
        for root in args.roots
        for f in root.glob("stroke-*")
        if (f / "shell.json").is_file()
    }
    if not states:
        p.error("No accepted checkpoints")
    mapping = prev = writer = old_root = previous_wall = None
    for s, path in sorted(states.items()):
        if prev is not None and old_root != path.parent:
            prev = None
            previous_wall = None
        row, mapping, prev = read(path, mapping, prev)
        if args.punch_wall:
            row, previous_wall = punch_wall(
                path, mapping, prev, previous_wall, args.punch_wall
            )
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys())
            writer.writeheader()
        writer.writerow(row)
        old_root = path.parent
