"""Cut-boundary shell replay; no parent equilibrium solves or experimental angles."""

import argparse
import hashlib
import json
from pathlib import Path

import basix
import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem
from mpi4py import MPI
from scipy.spatial import cKDTree
from agentfem import mesh
from agentfem.operators._plastic_shell import PlasticShellAssembly
from agentfem.constitutive._hill48 import HillPointMaterial
from agentfem.constitutive.quadrature import QuadratureField
from agentfem.boundary_models._rounded_corner import rounded_corner_gap_form
from agentfem.boundary_models._soft_pressure import exponential_pressure


def domain(stations):
    v = np.array([(x, y, 0.0) for x in stations for y in (0.0, 5.0)])
    cells = np.array(
        [
            c
            for i in range(0, len(v) - 2, 2)
            for c in ((i, i + 2, i + 1), (i + 1, i + 2, i + 3))
        ]
    )
    return mesh.from_arrays(
        cells=cells,
        coordinates=v,
        coordinate_element=ufl.Mesh(element("Lagrange", "triangle", 1, shape=(3,))),
        comm=MPI.COMM_SELF,
    )


def qcoords(dom, degree):
    qp, w = basix.make_quadrature(basix.CellType.triangle, degree)
    v = dom.geometry.x[dom.geometry.dofmaps[0]]
    return (np.column_stack((1 - qp.sum(axis=1), qp)) @ v)[:, :, :2], np.ptp(
        v[:, :, 0], axis=1
    )[:, None] * 5 * w


def run(root, fine, start, stop, extra, substeps, predict=False, spacing=1.0):
    if not np.isfinite(spacing) or spacing <= 0 or (not fine and spacing != 1.0):
        raise ValueError("Use a positive axial spacing with --fine.")
    paths = {float(p.name[7:]): p for d in [root, *extra] for p in d.glob("stroke-*")}
    if start not in paths or stop not in paths or stop <= start or substeps <= 0:
        raise ValueError(
            "Supply both endpoint checkpoints and a positive substep rate."
        )

    def files(s):
        path = paths[s]
        doc = json.loads((path / "shell.json").read_text())
        for record in (doc["bundle"]["record"], doc["section"]):
            if (digest := record.get("sha256")) and hashlib.sha256(
                (path / record["path"]).read_bytes()
            ).hexdigest() != digest:
                raise ValueError("Parent checkpoint digest mismatch.")
        with np.load(path / doc["bundle"]["record"]["path"]) as f:
            k = f["field_0_coordinates"]
            val = f["field_0_values"].ravel()
        xy = np.round(k[:, :2] * 175.0 / k[:, 0].max(), 7)
        with np.load(path / "tools.npz") as f:
            if f["time"].item() != doc["time"] or not np.isclose(f["last_down"][1], s):
                raise ValueError("Tool and shell checkpoint stations differ.")
            return doc, path, xy, k[:, 3:], val, f["last_down"], f["shear"]

    doc, path, xy, k, val, down, shear = files(start)
    identity = doc["path_identity"]
    ref = np.sort(xy[(k[:, 0] == 0) & (k[:, 1] == 0) & (xy[:, 1] == 0), 0])[::2]
    left, right = 20.0, 55.0
    stations = ref[(ref >= left) & (ref <= right)]
    if fine:
        stations = np.r_[
            np.concatenate(
                [
                    np.linspace(a, b, int(np.ceil((b - a) / spacing)) + 1)[:-1]
                    for a, b in zip(stations[:-1], stations[1:])
                ]
            ),
            right,
        ]
    parent = domain(ref)
    d = domain(stations)
    pv = parent.geometry.x[parent.geometry.dofmaps[0]][:, :, :2]

    def locate(pts):
        # Barycentric coordinates in the parent; exact point match for like meshes.
        delta = pts[None, :, :] - pv[:, 0, None, :]
        bary = delta @ np.linalg.inv(pv[:, 1:] - pv[:, :1])
        bary = np.concatenate((1 - bary.sum(axis=2, keepdims=True), bary), axis=2)
        cells = bary.min(axis=2).argmax(axis=0)
        b = bary[cells, np.arange(len(pts))]
        if b.min() < -1e-8:
            raise ValueError("Point outside parent")
        return cells, b

    def qmap(deg):
        cp, _ = qcoords(d, deg)
        pp, _ = qcoords(parent, deg)
        pts = cp.reshape(-1, 2)
        ci, _ = locate(pts)
        j = np.linalg.norm(pp[ci] - pts[:, None], axis=2).argmin(axis=1)
        if not fine:
            np.testing.assert_allclose(pp[ci, j], pts, atol=1e-9)
        return ci, j

    with np.load(path / doc["section"]["path"]) as f:
        mat = json.loads(str(f["identity"]))["materials"]
        mat.pop("model")
        W = fem.functionspace(
            d,
            mixed_element(
                [
                    element("P", "triangle", 2, shape=(3,)),
                    element("CR", "triangle", 1, shape=(3,)),
                ]
            ),
        )
        q = fem.Function(W)
        shell = PlasticShellAssembly(
            q, HillPointMaterial(**mat), thickness=0.78, layers=5
        )
        ci, j = qmap(2)
        key = parent.topology.original_cell_index[ci]
        rows = np.argsort(f["cell_keys"])[key]
        np.testing.assert_array_equal(f["cell_keys"][rows], key)
        snap = {
            name: f[name][rows, j].reshape(a.shape)
            for name, a in shell.section.snapshot().items()
        }
        shell.section.restore(snap)
    old = q.copy()
    target = q.copy()
    fixed = []
    extracts = []
    for field in range(2):
        for c in range(3):
            space, dofs = W.sub(field).sub(c).collapse()
            dofs = np.ravel(dofs)
            pts = space.tabulate_dof_coordinates()[:, :2]
            ci, b = locate(pts)
            vv = pv[ci]
            mids = (vv + vv[:, [1, 2, 0]]) / 2
            nodes = np.concatenate((vv, mids), axis=1) if field == 0 else mids
            basis = (
                np.column_stack((b * (2 * b - 1), 4 * b * b[:, [1, 2, 0]]))
                if field == 0
                else 1 - 2 * b[:, [2, 0, 1]]
            )
            mask = np.flatnonzero((k[:, 0] == field) & (k[:, 1] == c))
            dist, idx = cKDTree(xy[mask]).query(nodes)
            if dist.max() >= 1e-7:
                raise ValueError("Missing parent interpolation node.")
            extracts.append((dofs, mask[idx], basis))
            plane = (field, c) in ((0, 1), (1, 0), (1, 2))
            fixed.extend(
                dofs
                if plane
                else dofs[np.isclose(pts[:, 0], left) | np.isclose(pts[:, 0], right)]
            )

    def motion(values):
        a = np.zeros_like(q.x.array)
        for dofs, idx, basis in extracts:
            a[dofs] = (values[idx] * basis).sum(axis=1)
        return a

    initial = motion(val)
    q.x.array[:] = old.x.array[:] = shell._accepted_state.x.array[:] = initial
    shell.accepted_time = doc["time"]
    bc = fem.dirichletbc(target, np.unique(fixed).astype(np.int32))
    mid = ufl.variable(ufl.SpatialCoordinate(d) + ufl.split(q)[0])
    x, z = mid[0], mid[2]
    punch, h, dp, dh = [fem.Constant(d, 0.0) for _ in range(4)]
    gaps = [
        rounded_corner_gap_form(31 - x, z + 5.39, 5.0),
        rounded_corner_gap_form(x - 20, 6 - punch - z, 5.0),
        rounded_corner_gap_form(x - 81, 5.39 - h - z, 5.0, first_axis_backstop=50.0),
    ]
    du = ufl.split(q)[0] - ufl.split(old)[0]
    test = ufl.split(ufl.TestFunction(W))[0]
    work = 0
    memory = []
    ci, j = qmap(4)
    cells = np.arange(len(d.geometry.dofmaps[0]), dtype=np.int32)
    for i, (gap, ds) in enumerate(zip(gaps, (0.0, dp, dh))):
        n = ufl.diff(gap, mid)
        t = ufl.as_vector((n[2], 0.0, -n[0]))
        p = exponential_pressure(gap, clearance=0.39, pressure_at_touch=5.0)
        hist = QuadratureField.create(d, name=f"shear_{i}", degree=4)
        hist.assign(shear[i].reshape(-1, 6)[ci, j])
        trial = hist.function + 20 * ufl.dot(t, du + ufl.as_vector((0.0, 0.0, ds)))
        tau = ufl.min_value(0.144 * p, ufl.max_value(-0.144 * p, trial))
        work += ufl.dot(p * n - tau * t, test) * ufl.dx(
            metadata={"quadrature_degree": 4}
        )
        memory.append((hist, fem.Expression(tau, hist.points)))
        if i == 0:
            diag = fem.Expression(
                ufl.as_vector((x, z, p, (trial - tau) / 20)), hist.points
            )
    _, w = qcoords(d, 4)
    section_pts, sw = qcoords(d, 2)
    opts = dict(
        snes_atol=1e-7,
        snes_rtol=1e-10,
        snes_max_it=30,
        ksp_type="preonly",
        pc_type="lu",
        pc_factor_mat_solver_type="mumps",
    )
    last = start
    for s in sorted(s for s in paths if start < s <= stop):
        doc, pp, xy2, k2, values, end, _ = files(s)
        if doc["path_identity"] != identity:
            raise ValueError("Parent problem changed during replay.")
        np.testing.assert_array_equal(k, k2)
        np.testing.assert_array_equal(xy, xy2)
        dest = motion(values)
        steps = round((s - last) * substeps)
        if steps < 1:
            raise ValueError("substep too large")
        slip_integral = 0.0
        for l in range(1, steps + 1):
            alpha = l / steps
            target.x.array[:] = initial + alpha * (dest - initial)
            punch.value, h.value = (down + alpha * (end - down))[[1, 2]]
            dp.value, dh.value = ((end - down) / steps)[[1, 2]]
            dt = 8 * (s - last) / steps
            if predict:
                # Initial iterate only; the interior must still satisfy the
                # local equilibrium residual with committed layer histories.
                q.x.array[:] = old.x.array + (dest - initial) / steps
            shell.solve_increment(
                work, [bc], time=shell.accepted_time + dt, dt=dt, options=opts
            )
            xx, zz, pres, slip = diag.eval(d, cells).reshape(-1, 6, 4).T
            arc = (xx < 31) & (zz > -5.39) & (pres > 1e-8)
            slip_integral += np.sum(w.T * arc * abs(slip))
            for hist, ex in memory:
                hist.assign(ex.eval(d, cells).ravel())
            old.x.array[:] = q.x.array
        ang = np.degrees(np.arctan2(31 - xx[arc], zz[arc] + 5.39))
        hist = shell.section.snapshot()

        def moment(ff, rr):
            t = ff.reshape(-1, 5, 3, 3)[:, 2, :, 0]
            t = t / np.linalg.norm(t, axis=1)[:, None]
            return (rr.reshape(-1, 2, 3, 2)[:, 1, :, 0] * t).sum(axis=1)

        m = moment(hist["F"], hist["resultants"])
        # Report common fixed-material bin averages, not pointwise maxima on unlike meshes.
        bins = lambda pts, weights, M: [
            np.average(M[mask], weights=weights[mask])
            for lo, hi in [(30, 35), (35, 40), (40, 45)]
            for mask in [(pts >= lo) & (pts < hi)]
        ]
        print(
            json.dumps(
                dict(
                    mesh="fine" if fine else "parent",
                    max_axial_spacing_mm=float(np.diff(stations).max()),
                    stroke=s,
                    arc_deg=[min(ang), max(ang)],
                    active_ref_area=float(np.sum(w.T * arc)),
                    arc_slip_area_mm3=slip_integral,
                    moment=bins(section_pts[:, :, 0].ravel(), sw.ravel(), m),
                    motion_error=np.max(abs(q.x.array - dest)),
                )
            ),
            flush=True,
        )
        initial, down, last = dest, end, s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    p.add_argument("--start", type=float, default=10)
    p.add_argument("--stop", type=float, default=17)
    p.add_argument("--fine", action="store_true")
    p.add_argument("--spacing", type=float, default=1.0)
    p.add_argument("--substeps", type=int, default=8)
    p.add_argument("--predict", action="store_true")
    a = p.parse_args()
    run(a.root, a.fine, a.start, a.stop, a.extra, a.substeps, a.predict, a.spacing)
