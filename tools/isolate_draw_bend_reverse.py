"""Counterfactual fiber replay: isolate an observed positive bend in the straight channel.

Keep the saved mid-layer stretch, material, die bend and time stations.
This is not contact equilibrium and must not be used as a forming fix.
"""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .audit_draw_bend_quadrature import step
    from .audit_draw_bend_free_section import natural_section, material_edges
else:
    from audit_draw_bend_quadrature import step
    from audit_draw_bend_free_section import natural_section, material_edges


def p2_axial_hessian(path, doc, edge):
    """Second X derivative of each P2 triangle via its horizontal edge."""
    with np.load(path / doc["bundle"]["record"]["path"]) as f:
        k = f["field_0_coordinates"]
        u = f["field_0_values"].ravel()
    H = []
    for y in (0, k[:, 1].max()):
        coords = []
        for c in (0, 2):
            i = np.flatnonzero((k[:, 1] == y) & (k[:, 3] == 0) & (k[:, 4] == c))
            i = i[np.argsort(k[i, 0])]
            ref = k[i, 0].astype(float) * 175.0 / k[i, 0].max()
            np.testing.assert_allclose(ref[::2], edge, rtol=0, atol=1e-6)
            coords.append((ref if c == 0 else 0.0) + u[i])
        r = np.column_stack(coords)
        H.append(
            4.0 * (r[:-2:2] - 2.0 * r[1::2] + r[2::2]) / np.diff(edge)[:, None] ** 2
        )
    return np.stack(H, axis=1).reshape(-1, 2)


def mean_membrane_stretch(l):
    """Patch test: remove only the within-strip-interval midsurface stretch fluctuation."""
    l = np.asarray(l)
    if l.ndim != 3 or l.shape[0] % 2 or l.shape[1:] != (3, 5):
        raise ValueError(
            "Expected the three equal area points of each triangle pair and five layers."
        )
    mid = l[..., 2]
    mean = np.repeat(mid.reshape(-1, 6).mean(axis=1), 6).reshape(mid.shape)
    return l + (mean - mid)[..., None]


def membrane_control(l, target, w, plastic, eq, C, A, tab, sy):
    """Enforce N per unit reference width without changing layer stretch differences."""

    def residual(dx):
        stretch = l + dx[..., None]
        if np.any(stretch <= 0):
            raise ValueError("Nonpositive layer stretch in force replay.")
        tau = step(np.log(stretch), plastic.copy(), eq.copy(), C, A, tab, sy)
        return (tau / stretch) @ w - target

    lo = np.full_like(target, -0.002)
    hi = -lo
    for _ in range(7):
        flo = residual(lo)
        fhi = residual(hi)
        if np.all(flo <= 0) and np.all(fhi >= 0):
            break
        lo = np.where(flo > 0, lo * 2, lo)
        hi = np.where(fhi < 0, hi * 2, hi)
    else:
        raise ValueError("Section axial force cannot be bracketed.")
    for _ in range(42):
        mid = (lo + hi) / 2
        r = residual(mid)
        if np.max(abs(r)) < 1e-6 and np.max(hi - lo) < 1e-10:
            break
        lo = np.where(r < 0, mid, lo)
        hi = np.where(r >= 0, mid, hi)
    else:
        raise ValueError("Section force residual exceeds 1e-6 N/mm.")
    return l + mid[..., None]


def run(roots, force_control=False):
    paths = {float(p.name[7:]): p for r in roots for p in r.glob("stroke-*")}
    if not paths or max(paths) != 70.0:
        raise ValueError("Use forming histories through 70 mm.")
    identity = None
    histories = {}
    h = 0.78
    z, w = (v * h / 2 for v in np.polynomial.legendre.leggauss(5))
    for stroke, path in sorted(paths.items()):
        doc = json.loads((path / "shell.json").read_text())
        if identity is not None and doc["path_identity"] != identity:
            raise ValueError("Mixed path identities.")
        identity = doc["path_identity"]
        with np.load(path / doc["section"]["path"]) as f:
            order = np.argsort(f["cell_keys"])
            layer_F = f["F"][order]
            F = layer_F[..., :, 0]
            mat = json.loads(str(f["identity"]))["materials"]
            N = f["resultants"][order].reshape(*F.shape[:2], 2, 3, 2)[:, :, 0, :, 0]
        edge, center = material_edges(path, doc)
        x, zz = center.T
        radial = (31.0 - x) ** 2 + (zz + 5.39) ** 2
        on_arc = (x < 31) & (zz > -5.39) & (radial < (5.0 + h / 2) ** 2)
        if not histories:
            seen = np.zeros_like(on_arc)
            upstream = np.zeros_like(on_arc)
            traversed = np.zeros_like(on_arc)
            touched = np.zeros_like(on_arc)
        upstream |= x >= 31.0
        traversed |= upstream & on_arc
        seen |= on_arc
        # Coordinates are sampled at the middle of each material interval
        # on edge y=0. The vertical faces overlap only between their two
        # fillet tangent stations. No flange-angle threshold enters here.
        channel = seen & (zz < -5.39) & (zz > 6.0 - stroke)
        l = np.linalg.norm(F, axis=-1)
        # Sensitivity to keeping the current lever arm instead of the
        # reference layer spacing. Use the saved mid-layer normal stretch,
        # not an assigned Poisson ratio or target flange rotation.
        middle = layer_F[:, :, 2]
        thickness_ratio = np.linalg.det(middle) / np.linalg.norm(
            np.cross(middle[..., 0], middle[..., 1]), axis=-1
        )
        thickness_adjusted = l[:, :, 2, None] + thickness_ratio[..., None] * (
            l - l[:, :, 2, None]
        )
        H = p2_axial_hessian(path, doc, edge)
        dx = F[:, :, 2, 0]
        dz = F[:, :, 2, 2]
        geometric_turn = (dx * H[:, None, 1] - dz * H[:, None, 0]) / (dx * dx + dz * dz)
        geometric_stretch = l[:, :, 2, None] - geometric_turn[..., None] * z
        if np.any(geometric_stretch <= 0):
            raise ValueError("Offset layer folds for geometric curvature replay.")
        slope = (l[:, :, -1] - l[:, :, 0]) / (z[-1] - z[0])
        override = channel.repeat(2)[:, None] & (slope < 0.0)
        touched |= override.reshape(len(touched), -1).any(axis=1)
        E, nu = mat["young"], mat["poisson"]
        C = E / (1.0 - nu**2) * np.array([[1, nu], [nu, 1]])
        a, b, c = 1 / np.square(mat["ratios"][:3])
        A = np.array([[a, -(a + b - c) / 2], [-(a + b - c) / 2, b]])
        additional = []
        if force_control:
            name = "channel_mean_axial_force"
            if name not in histories:
                histories[name] = np.zeros((*l.shape, 2)), np.zeros_like(l)
            sel = np.broadcast_to(channel.repeat(2)[:, None], l.shape[:2])
            fixed = l.copy()
            if np.any(sel):
                t = F[:, :, 2] / l[:, :, 2, None]
                nx = (t * N).sum(axis=-1)
                target = np.repeat(nx.reshape(-1, 6).mean(axis=1), 6).reshape(nx.shape)
                pp, eq = histories[name]
                fixed[sel] = membrane_control(
                    l[sel],
                    target[sel],
                    w,
                    pp[sel],
                    eq[sel],
                    C,
                    A,
                    mat["plastic_strain"],
                    mat["yield_stress"],
                )
            additional = [(name, np.log(fixed))]
        for name, strain in (
            *additional,
            ("saved", np.log(l)),
            ("mean_membrane_stretch", np.log(mean_membrane_stretch(l))),
            ("current_thickness_lever", np.log(thickness_adjusted)),
            ("p2_geometry_curvature", np.log(geometric_stretch)),
            (
                "suppress_reverse",
                np.where(override[..., None], np.log(l[:, :, 2:3]), np.log(l)),
            ),
            (
                "suppress_after_flat_and_arc",
                np.where(
                    (override & traversed.repeat(2)[:, None])[..., None],
                    np.log(l[:, :, 2:3]),
                    np.log(l),
                ),
            ),
        ):
            if name not in histories:
                histories[name] = np.zeros((*strain.shape, 2)), np.zeros_like(strain)
            step(
                strain,
                *histories[name],
                C,
                A,
                mat["plastic_strain"],
                mat["yield_stress"],
            )
    out = {}
    for name, (plastic, eq) in histories.items():
        q = natural_section(
            plastic[..., 0] + nu * plastic[..., 1], z, w, modulus=E / (1.0 - nu**2)
        )
        curv = -q[..., 1].reshape(len(edge) - 1, -1).mean(axis=1)
        theta = np.rad2deg(np.r_[0.0, np.cumsum(np.diff(edge) * curv)])
        out[name] = {
            f"turn_to_{s}_deg": float(np.interp(s, edge, theta))
            for s in (35, 55, 75, 95, 130)
        }
        out[name]["turn_by_region_deg"] = np.diff(
            np.interp([0, 30, 35, 55, 75, 95, 130], edge, theta)
        ).tolist()
    out["affected_material_intervals_mm"] = (
        np.column_stack((edge[:-1], edge[1:]))[touched].round(4).tolist()
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument(
        "--force-control",
        action="store_true",
        help="In the straight channel replace axial force fluctuations by the measured strip interval mean.",
    )
    args = p.parse_args()
    print(json.dumps(run(args.roots, args.force_control), indent=2))
