"""Independent plane-strain fiber replay along saved axial stretches (no global solve)."""

import argparse
import json
from pathlib import Path

import numpy as np


def quadrature(method):
    if method == "simpson5":
        return np.linspace(-1, 1, 5), np.array([1, 4, 2, 4, 1]) / 6
    return np.polynomial.legendre.leggauss(int(method.removeprefix("gauss")))


def step(strain, plastic, eq, C, A, tab, sy):
    # Plane strain ey=0; free thickness stress. Plastic flow in log stretches:
    # tau = C(e-ep); delta_ep = gamma*A*tau; delta_eq = gamma*q.
    trial = -plastic @ C.T
    trial[..., 0] += C[0, 0] * strain
    trial[..., 1] += C[1, 0] * strain

    def norm(t):
        return np.sqrt(np.maximum((t * (t @ A.T)).sum(axis=-1), 0))

    active = norm(trial) > np.interp(eq, tab, sy) + 1e-8
    if np.any(active):
        t0, p = trial[active], eq[active]
        B = C @ A

        def at(g):
            a, b, c, d = (g * B[0, 0] + 1, g * B[0, 1], g * B[1, 0], g * B[1, 1] + 1)
            return (
                np.column_stack(
                    (d * t0[:, 0] - b * t0[:, 1], a * t0[:, 1] - c * t0[:, 0])
                )
                / (a * d - b * c)[:, None]
            )

        def err(g):
            q = norm(at(g))
            return q - np.interp(p + g * q, tab, sy)

        lo = np.zeros_like(p)
        hi = np.full_like(p, 1 / float(C[0, 0]))
        for _ in range(30):
            pos = err(hi) > 0
            if not np.any(pos):
                break
            hi[pos] *= 2
        else:
            raise RuntimeError("Cannot bracket fiber plastic return")
        for _ in range(38):
            mid = (hi + lo) * 0.5
            pos = err(mid) > 0
            lo = np.where(pos, mid, lo)
            hi = np.where(pos, hi, mid)
        tau = at(hi)
        plastic[active] += hi[:, None] * (tau @ A.T)
        eq[active] += hi * norm(tau)
        trial[active] = tau
    return trial[..., 0]


def run(roots):
    paths = {float(p.name[7:]): p for root in roots for p in root.glob("stroke-*")}
    if not paths or max(paths) != 70:
        raise ValueError("Expected accepted forming history through 70 mm")
    methods = ["gauss5", "simpson5", "gauss15", "gauss31"]
    fibers = {}
    z, w = quadrature("gauss5")
    h = 0.78
    ident = None
    for s, path in sorted(paths.items()):
        doc = json.loads((path / "shell.json").read_text())
        if ident is not None and doc["path_identity"] != ident:
            raise ValueError("Mismatched parent path")
        ident = doc["path_identity"]
        with np.load(path / doc["section"]["path"]) as data:
            order = np.argsort(data["cell_keys"])
            F = data["F"][order, ..., :, 0]
            mat = json.loads(str(data["identity"]))["materials"]
            saved = data["resultants"][order].reshape(*F.shape[:2], 2, 3, 2)[
                :, :, 1, :, 0
            ]
        base = F[:, :, 2, :]
        slope = (F[:, :, -1, :] - F[:, :, 0, :]) / (z[-1] - z[0])
        np.testing.assert_allclose(
            base[:, :, None, :] + slope[:, :, None, :] * z[:, None],
            F,
            atol=1e-10,
            rtol=0,
        )
        E, nu = mat["young"], mat["poisson"]
        C = E / (1 - nu**2) * np.array([[1, nu], [nu, 1]])
        a, b, c = 1 / np.square(mat["ratios"][:3])
        A = np.array([[a, -(a + b - c) / 2], [-(a + b - c) / 2, b]])
        t = base / np.linalg.norm(base, axis=-1, keepdims=True)
        out = {}
        for name in methods:
            zz, ww = quadrature(name)
            col = base[:, :, None, :] + slope[:, :, None, :] * zz[:, None]
            stretch = np.linalg.norm(col, axis=-1)
            if name not in fibers:
                fibers[name] = (np.zeros((*stretch.shape, 2)), np.zeros_like(stretch))
            tau = step(
                np.log(stretch),
                *fibers[name],
                C,
                A,
                mat["plastic_strain"],
                mat["yield_stress"],
            )
            alignment = np.sum(col * t[:, :, None, :], axis=-1) / stretch
            out[name] = ((tau / stretch * alignment) @ (zz * ww)) * (h / 2) ** 2
    with np.load(path / doc["bundle"]["record"]["path"]) as data:
        k = data["field_0_coordinates"]
    edge = np.sort(k[(k[:, 1] == 0) & (k[:, 3] == 0) & (k[:, 4] == 0), 0])[::2]
    edge = edge * 175.0 / edge.max()
    out["saved"] = (saved * t).sum(axis=-1)
    section = {k: v.reshape(-1, 6).mean(axis=1) for k, v in out.items()}
    D = E * h**3 / (12 * (1 - nu**2))
    mask = edge[1:] <= 130.000001
    angles = {
        k: float(np.rad2deg(np.diff(edge)[mask] @ v[mask] / D))
        for k, v in section.items()
    }
    return dict(
        stations=len(paths),
        longest_spacing_mm=float(np.diff([0, *sorted(paths)]).max()),
        elastic_rotation_estimate_deg=angles,
        peak_section_difference_N={
            k: float(abs(v - section["gauss5"]).max()) for k, v in section.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    print(json.dumps(run(p.parse_args().roots), indent=2))
