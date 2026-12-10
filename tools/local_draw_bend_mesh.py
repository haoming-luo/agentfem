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

if __package__:
    from .audit_draw_bend_free_section import free_from_plastic
    from .compare_draw_bend_energy_figure import plastic_work_density
else:
    from audit_draw_bend_free_section import free_from_plastic
    from compare_draw_bend_energy_figure import plastic_work_density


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


def contact_nodes(*,vertices_only=False):
    if vertices_only:
        # Linear triangle tributaries. On a uniform one-row strip the two
        # width edges together carry one pitch of area per interior station.
        return np.array([[0.,0.],[1.,0.],[0.,1.]]),np.full(3,1./6.)
    # Lump the three vertex masses on each of the four linear subtriangles
    # of a P2 triangle. All P2 nodes carry positive area and linear work is exact.
    return (
        np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
        ),
        np.array([1, 1, 1, 3, 3, 3]) / 24.0,
    )


def run(
    root,
    fine,
    start,
    stop,
    extra,
    substeps,
    predict=False,
    spacing=1.0,
    face=False,
    cut=(20.0, 55.0),
    band_start=30.0,
    elastic_slip=None,
    nodal=False,
    wall_stiffness=None,
    wall_ramp=0.0,
    end_wrench=False,
    vertices_only=False,
):
    if (
        not np.isfinite(wall_ramp)
        or wall_ramp < 0
        or (wall_ramp and wall_stiffness is None)
    ):
        raise ValueError(
            "Use a nonnegative switch-on distance with the lateral wall test."
        )
    if wall_stiffness is not None and (
        not face or not np.isfinite(wall_stiffness) or wall_stiffness <= 0
    ):
        raise ValueError(
            "Wall overclosure control needs --face and a positive stiffness in MPa/mm."
        )
    if elastic_slip is not None and (
        not np.isfinite(elastic_slip) or elastic_slip <= 0
    ):
        raise ValueError("Allowable elastic slip must be positive, in mm.")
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
    left, right = cut
    if left not in ref or right not in ref or not left <= band_start <= right - 15.0:
        raise ValueError(
            "Cuts must be parent vertices and contain the three 5 mm bins."
        )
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

    def qmap(deg, points=None):
        cp, _ = qcoords(d, deg)
        if points is not None:
            v = d.geometry.x[d.geometry.dofmaps[0]]
            cp = (np.column_stack((1.0 - points.sum(axis=1), points)) @ v)[:, :, :2]
        pp, _ = qcoords(parent, deg)
        pts = cp.reshape(-1, 2)
        ci, _ = locate(pts)
        j = np.linalg.norm(pp[ci] - pts[:, None], axis=2).argmin(axis=1)
        if not fine and points is None:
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
                else dofs[
                    np.isclose(pts[:, 0], left)
                    | (np.isclose(pts[:, 0], right) & (not end_wrench))
                ]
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
    punch, h, dp, dh = [fem.Constant(d, 0.0) for _ in range(4)]
    wall_fraction = fem.Constant(d, 0.0 if wall_ramp else 1.0)
    punch.value, h.value = down[1], down[2]
    work = 0
    if end_wrench:
        from dolfinx import mesh as dm
        if __package__:
            from .audit_draw_bend_cut_wrench import measure as cut_load
        else:
            from audit_draw_bend_cut_wrench import measure as cut_load

        facets = dm.locate_entities_boundary(d, 1, lambda x: np.isclose(x[0], right))
        tags = dm.meshtags(d, 1, facets, np.ones(len(facets), dtype=np.int32))
        ds_end = ufl.Measure("ds", domain=d, subdomain_data=tags)(1)
        end_load = fem.Constant(d, np.zeros(3))
        vut, vrot = ufl.split(ufl.TestFunction(W))
        # Plane-strain right cut. Translational force and Y couple are
        # integrated over its 5 mm reference width, left cut is kinematic.
        work = (
            (end_load[0] * vut[0] + end_load[1] * vut[2] + end_load[2] * vrot[1]) / 5.0
        ) * ds_end
        wrench_keys = ("outboard_Fx_N", "outboard_Fz_N", "outboard_My_Nmm")
        row, wm = cut_load(path, right)
        last_load = np.array([row[key] for key in wrench_keys])
    memory = []
    nodal=nodal or vertices_only
    points, weights = contact_nodes(vertices_only=vertices_only)
    ci, j = qmap(4, points if nodal else None)
    cells = np.arange(len(d.geometry.dofmaps[0]), dtype=np.int32)
    measure = ufl.Measure(
        "dx",
        domain=d,
        metadata=(
            {
                "quadrature_rule": "custom",
                "quadrature_points": points,
                "quadrature_weights": weights,
            }
            if nodal
            else {"quadrature_degree": 4}
        ),
    )
    for i, ds in enumerate((0.0, dp, dh)):
        point = mid
        du = ufl.split(q)[0] - ufl.split(old)[0]
        test = ufl.split(ufl.TestFunction(W))[0]
        if face:
            placement = shell.face_position(signed_offset=-0.39 if i == 0 else 0.39)
            point = ufl.variable(placement)
            du = placement - ufl.replace(placement, {q: old})
            test = ufl.derivative(placement, q, ufl.TestFunction(W))
        x, z = point[0], point[2]
        gap = (
            rounded_corner_gap_form(31 - x, z + 5.39, 5.0)
            if i == 0
            else rounded_corner_gap_form(x - 20, 6 - punch - z, 5.0)
            if i == 1
            else rounded_corner_gap_form(
                x - 81, 5.39 - h - z, 5.0, first_axis_backstop=50.0
            )
        )
        n = ufl.diff(gap, point)
        t = ufl.as_vector((n[2], 0.0, -n[0]))
        # Keep the aligned flat's force-opening law identical. Do not count
        # the half thickness twice by applying a midsurface onset to a face.
        p = exponential_pressure(
            gap + (0.39 if face else 0), clearance=0.39, pressure_at_touch=5.0
        )
        if i != 2 and wall_stiffness is not None:
            # Controlled sensitivity: physically occupied sheet faces cannot
            # cross vertical tool walls. Do not stiffen horizontal clamp
            # surfaces, whose displacement comes from the softened parent.
            p += wall_fraction * wall_stiffness * n[0] ** 2 * ufl.max_value(-gap, 0.0)
        if nodal:
            el = basix.ufl.quadrature_element(
                d.basix_cell(), points=points, weights=weights
            )
            hist = QuadratureField(
                fem.Function(fem.functionspace(d, el), name=f"shear_{i}"),
                points,
                weights,
                (),
            )
        else:
            hist = QuadratureField.create(d, name=f"shear_{i}", degree=4)
        saved_tau = shear[i].reshape(-1, 6)[ci, j]
        dsheet = ufl.dot(t, du + ufl.as_vector((0.0, 0.0, ds)))
        if elastic_slip is None:
            hist.assign(saved_tau)
            trial = hist.function + 20 * dsheet
            tau = ufl.min_value(0.144 * p, ufl.max_value(-0.144 * p, trial))
            accepted, sliding = tau, (trial - tau) / 20
        else:
            # History is elastic slip as a fraction of its limit, not traction.
            # Pressure changes must not create slip at a stationary contact.
            cap = 0.144 * fem.Expression(p, hist.points).eval(d, cells).ravel()
            hist.assign(
                np.clip(
                    np.divide(saved_tau, cap, out=np.zeros_like(cap), where=cap > 0),
                    -1.0,
                    1.0,
                )
            )
            trial = hist.function + dsheet / elastic_slip
            accepted = ufl.conditional(
                ufl.gt(p, 0.0), ufl.max_value(-1.0, ufl.min_value(trial, 1.0)), 0.0
            )
            tau = 0.144 * p * accepted
            sliding = ufl.conditional(
                ufl.gt(p, 0.0), (trial - accepted) * elastic_slip, 0.0
            )
        work += ufl.dot(p * n - tau * t, test) * measure
        memory.append((hist, fem.Expression(accepted, hist.points)))
        if i == 0:
            diag = fem.Expression(ufl.as_vector((x, z, p, sliding)), hist.points)
        if i == 1 and face:
            punch_diag = fem.Expression(ufl.as_vector((x, z)), hist.points)
    _, w = qcoords(d, 4)
    if nodal:
        v = d.geometry.x[d.geometry.dofmaps[0]]
        w = np.ptp(v[:, :, 0], axis=1)[:, None] * 5 * weights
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
        if end_wrench:
            row, wm = cut_load(pp, right, wm)
            new_load = np.array([row[key] for key in wrench_keys])
        steps = round((s - last) * substeps)
        if steps < 1:
            raise ValueError("substep too large")
        slip_integral = 0.0
        for l in range(1, steps + 1):
            alpha = l / steps
            if end_wrench:
                end_load.value = last_load + alpha * (new_load - last_load)
            if wall_ramp:
                wall_fraction.value = min(
                    1.0, ((last - start) + alpha * (s - last)) / wall_ramp
                )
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
            xx, zz, pres, slip = diag.eval(d, cells).reshape(len(cells), -1, 4).T
            arc = (xx < 31) & (zz > -5.39) & (pres > 1e-8)
            slip_integral += np.sum(w.T * arc * abs(slip))
            for hist, ex in memory:
                hist.assign(ex.eval(d, cells).ravel())
            old.x.array[:] = q.x.array
        ang = np.degrees(np.arctan2(31 - xx[arc], zz[arc] + 5.39))
        overlap = None
        if face:
            px, pz = punch_diag.eval(d, cells).reshape(-1, 2).T
            use = (pz > 6.0 - s) & (pz < -5.39)
            if np.any(use):
                overlap = float(np.maximum(25.0 - px[use], 0.0).max())
        hist = shell.section.snapshot()
        layer_w=.39*np.polynomial.legendre.leggauss(5)[1]
        plastic=sum(wj*plastic_work_density(hist[f"layer_{j}_equivalent_plastic_strain"].reshape(sw.shape),
                    mat["plastic_strain"],mat["yield_stress"]) for j,wj in enumerate(layer_w))
        fp = np.stack(
            [hist[f"layer_{i}_plastic_deformation_gradient"] for i in range(5)], axis=-3
        )
        free = -free_from_plastic(fp, mat, 0.78)[0][..., 1].ravel()

        def moment(ff, rr):
            t = ff.reshape(-1, 5, 3, 3)[:, 2, :, 0]
            t = t / np.linalg.norm(t, axis=1)[:, None]
            return (rr.reshape(-1, 2, 3, 2)[:, 1, :, 0] * t).sum(axis=1)

        m = moment(hist["F"], hist["resultants"])
        # Report common fixed-material bin averages, not pointwise maxima on unlike meshes.
        bins = lambda pts, weights, M: [
            np.average(M[mask], weights=weights[mask])
            for lo in (band_start, band_start + 5, band_start + 10)
            for hi in (lo + 5,)
            for mask in [(pts >= lo) & (pts < hi)]
        ]
        edges = np.r_[np.arange(left, right, 5.0), right]
        refx = section_pts[:, :, 0].ravel()
        # Integrals, not unweighted point means: bins add up to the total
        # moment integral even where the element pitch is nonuniform.
        seg, _ = np.histogram(refx, bins=edges, weights=sw.ravel() * m / 5.0)
        print(
            json.dumps(
                dict(
                    mesh="fine" if fine else "parent",
                    contact_geometry="face" if face else "midsurface",
                    elastic_slip_limit_mm=elastic_slip,
                    contact_sampling="linear_vertices" if vertices_only else "P2_lumped_nodes" if nodal else "degree4_area",
                    wall_stiffness_MPa_per_mm=wall_stiffness,
                    wall_ramp_mm=wall_ramp,
                    max_punch_straight_face_overlap_mm=overlap,
                    cut_mm=[left, right],
                    cut_plastic_J=float(np.sum(sw*plastic)/1000.),
                    right_end="parent_outboard_wrench"
                    if end_wrench
                    else "parent_motion",
                    band_start_mm=band_start,
                    moment_length_integral_Nmm=float(np.dot(m, sw.ravel()) / 5.0),
                    bin_edges_mm=edges.tolist(),
                    bin_integrals_Nmm=seg.tolist(),
                    free_turn_deg_by_bin=np.degrees(
                        np.histogram(refx, bins=edges, weights=sw.ravel() * free / 5.0)[
                            0
                        ]
                    ).tolist(),
                    max_axial_spacing_mm=float(np.diff(stations).max()),
                    stroke=s,
                    arc_deg=[float(ang.min()), float(ang.max())] if ang.size else None,
                    active_ref_area=float(np.sum(w.T * arc)),
                    arc_slip_area_mm3=slip_integral,
                    moment=bins(section_pts[:, :, 0].ravel(), sw.ravel(), m),
                    motion_error=np.max(abs(q.x.array - dest)),
                )
            ),
            flush=True,
        )
        initial, down, last = dest, end, s
        if end_wrench:
            last_load = new_load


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
    p.add_argument(
        "--face",
        action="store_true",
        help="Local fixed-thickness face gap, slip and virtual work",
    )
    p.add_argument(
        "--cut", nargs=2, type=float, default=(20.0, 55.0), metavar=("LEFT", "RIGHT")
    )
    p.add_argument("--band-start", type=float, default=30.0)
    p.add_argument(
        "--elastic-slip-mm",
        type=float,
        help="Use a pressure-dependent tangential penalty with this elastic slip limit.",
    )
    p.add_argument(
        "--nodal",
        action="store_true",
        help="Contact at P2 nodes with positive tributary areas; not an S4R element.",
    )
    p.add_argument(
        "--wall-stiffness",
        type=float,
        help="Diagnostic physical-face lateral overclosure penalty in MPa/mm.",
    )
    p.add_argument("--linear-contact-nodes",action="store_true",
                   help="Use only the original vertex stations for nodal tool work; shell interpolation is unchanged.")
    p.add_argument(
        "--wall-ramp-mm",
        type=float,
        default=0.0,
        help="Switch on the diagnostic overclosure control over this local punch travel.",
    )
    p.add_argument(
        "--outboard-wrench",
        action="store_true",
        help="Drive the right cut by actual external force and moment, not its saved motion.",
    )
    a = p.parse_args()
    run(
        a.root,
        a.fine,
        a.start,
        a.stop,
        a.extra,
        a.substeps,
        a.predict,
        a.spacing,
        a.face,
        a.cut,
        a.band_start,
        a.elastic_slip_mm,
        a.nodal,
        a.wall_stiffness,
        a.wall_ramp_mm,
        a.outboard_wrench,
        a.linear_contact_nodes,
    )
