"""Standalone Hill48 point replay for the frozen 80–81 mm draw-bend strip.

Reads checkpoints only. No AgentFEM material, shell or contact solver imports.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def transpose(a):
    return a.swapaxes(-1, -2)


def response(f, fp, mat):
    fe = f @ np.linalg.inv(fp)
    b, v = np.linalg.eigh(transpose(fe) @ fe)
    mu = mat["young"] / (2 * (1 + mat["poisson"]))
    lam = 2 * mu * mat["poisson"] / (1 - 2 * mat["poisson"])
    logb = np.log(b)
    s = mu * logb + 0.5 * lam * logb.sum(axis=-1, keepdims=True)
    mandel = (v * s[..., None, :]) @ transpose(v)
    tau = fe @ mandel @ np.linalg.inv(fe)
    a, b, c, xy, xz, yz = 1 / np.square(mat["ratios"])
    h = np.array([(b + c - a) / 2, (c + a - b) / 2, (a + b - c) / 2])
    diag = np.diagonal(mandel, axis1=-2, axis2=-1)
    dif = diag[..., [1, 2, 0]] - diag[..., [2, 0, 1]]
    shear = mandel[..., [0, 0, 1], [1, 2, 2]]
    sh = 3 * np.array([xy, xz, yz])
    q = np.sqrt((h * dif**2 + sh * shear**2).sum(axis=-1))
    n = np.concatenate(
        (
            (h[1] * (-dif[..., 1]) + h[2] * dif[..., 2])[..., None],
            (h[0] * dif[..., 0] - h[2] * dif[..., 2])[..., None],
            sh * shear / 2,
        ),
        axis=-1,
    ) / np.maximum(q[..., None], 1e-100)
    return q, n, tau


def update(f, old, p, mat):
    strength = lambda v: np.interp(v, mat["plastic_strain"], mat["yield_stress"])
    q, _, tau = response(f, old, mat)
    active = q - strength(p) > 1e-8
    fp, ep = old.copy(), p.copy()
    if active.any():

        def residual(y):
            a, b, c, d, e, g = y.T
            D = np.stack([a, c, d, c, b, e, d, e, -a - b], axis=-1).reshape(-1, 3, 3)
            w, v = np.linalg.eigh(D)
            trial = ((v * np.exp(w[:, None, :])) @ transpose(v)) @ old[active]
            q, n, t = response(f[active], trial, mat)
            r = np.column_stack(
                (
                    y[:, :5] - g[:, None] * n,
                    (q - strength(p[active] + g)) / mat["young"],
                )
            )
            return r, trial, t

        y = np.zeros((active.sum(), 6))
        for _ in range(20):
            r, trial, t = residual(y)
            if np.max(abs(r)) < 1e-13:
                break
            delta = 1e-8 * np.eye(6)
            jac = np.stack(
                [(residual(y + h)[0] - residual(y - h)[0]) / 2e-8 for h in delta],
                axis=-1,
            )
            y -= np.linalg.solve(jac, r[..., None])[..., 0]
        else:
            raise ValueError("Point return failed")
        if np.min(y[:, 5]) < 0:
            raise ValueError("Negative plastic multiplier")
        fp[active], ep[active], tau[active] = trial, p[active] + y[:, 5], t
    return fp, ep, tau


def replay(root):
    peak_s, peak_p = np.zeros(5), np.zeros(5)
    peak_m = 0.0
    for step in range(240, 561):
        path = root / f"stroke-{step / 8:g}"
        doc = json.loads((path / "shell.json").read_text())
        if doc["time"] != step + 17:
            raise ValueError("Nonconsecutive accepted step")
        with np.load(path / doc["section"]["path"]) as a:
            ids = [a["cell_keys"].tolist().index(k) for k in (56, 57)]
            mat = json.loads(str(a["identity"]))["materials"]
            f = a["F"][ids].reshape(-1, 3, 3)
            expected = np.stack(
                [a[f"layer_{i}_plastic_deformation_gradient"][ids] for i in range(5)],
                axis=2,
            ).reshape(-1, 3, 3)
            target = np.stack(
                [a[f"layer_{i}_equivalent_plastic_strain"][ids] for i in range(5)],
                axis=2,
            ).ravel()
            moment = a["resultants"][ids].reshape(6, 2, 3, 2)[:, 1]
        if step == 240:
            fp, p = expected, target
            identity = doc["path_identity"]
            continue
        if identity != doc["path_identity"]:
            raise ValueError("Checkpoint identity changed during replay")
        fp, p, tau = update(f, fp, p, mat)
        # Independent stress readback from stored Fp via left principal directions.
        u, s, _ = np.linalg.svd(f @ np.linalg.inv(expected))
        logs = np.log(s)
        principal = mat["young"] / (1 + mat["poisson"]) * (
            logs - logs.mean(axis=1, keepdims=True)
        ) + mat["young"] / (3 * (1 - 2 * mat["poisson"])) * logs.sum(
            axis=1, keepdims=True
        )
        saved = (u * principal[:, None, :]) @ transpose(u)
        ds = (tau - saved) / np.linalg.det(f)[:, None, None]
        peak_s = np.maximum(peak_s, abs(ds.reshape(6, 5, 3, 3)).max(axis=(0, 2, 3)))
        peak_p = np.maximum(peak_p, abs(p - target).reshape(6, 5).max(axis=0))
        z, w = np.polynomial.legendre.leggauss(5)
        nominal = tau @ transpose(np.linalg.inv(f))
        m = np.einsum(
            "l,qlij->qij", z * w * (0.78 / 2) ** 2, nominal.reshape(6, 5, 3, 3)[..., :2]
        )
        peak_m = float(np.maximum(peak_m, abs(m - moment).max()))
    print(
        json.dumps(
            dict(
                max_stress_MPa=peak_s.tolist(),
                max_peeq=peak_p.tolist(),
                max_moment_N=peak_m,
            ),
            indent=2,
        )
    )
    if (
        not np.isfinite([*peak_s, *peak_p, peak_m]).all()
        or max(peak_s) > 1e-3
        or max(peak_p) > 1e-8
        or peak_m > 1e-4
    ):
        raise ValueError("Replay disagrees with accepted history")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    replay(parser.parse_args().checkpoints)
