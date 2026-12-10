"""Read the frozen flat NUMISHEET strip checkpoint; never update material history."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(path):
    doc = json.loads((path / "shell.json").read_text())
    with np.load(path / doc["section"]["path"]) as a:
        F = a["F"]
        fp = np.stack(
            [a[f"layer_{i}_plastic_deformation_gradient"] for i in range(5)], axis=2
        )
        stored = a["resultants"].reshape(*F.shape[:2], 2, 3, 2)
        ep = np.stack(
            [a[f"layer_{i}_equivalent_plastic_strain"] for i in range(5)], axis=2
        )
        keys = a["cell_keys"]
    u, s, _ = np.linalg.svd(F @ np.linalg.inv(fp))
    e = np.log(s)
    young, nu, h = 206000.0, 0.3, 0.78
    tau = young / (1 + nu) * (e - e.mean(axis=-1, keepdims=True)) + young / (
        3 * (1 - 2 * nu)
    ) * e.sum(axis=-1, keepdims=True)
    tau = (u * tau[..., None, :]) @ u.swapaxes(-1, -2)
    P = tau @ np.linalg.inv(F).swapaxes(-1, -2)
    z, w = np.polynomial.legendre.leggauss(5)
    z, w = z * h / 2, w * h / 2
    normals = np.cross(F[..., :, 0], F[..., :, 1])
    thickness = (np.linalg.det(F) / np.linalg.norm(normals, axis=-1)) @ w
    N, M = (np.einsum("l,cqlij->cqij", v, P[..., :2]) for v in (w, w * z))
    np.testing.assert_allclose(np.stack([N, M], axis=2), stored, atol=1e-7, rtol=1e-10)
    t = F[..., 0] / np.linalg.norm(F[..., 0], axis=-1, keepdims=True)
    stress = np.einsum("...i,...ij,...j->...", t, tau, t) / np.linalg.det(F)
    m = np.sum(M[..., 0] * t[:, :, 2, :], axis=-1)
    # Each interval consists of two equal-area triangles with three equal quadrature weights.
    # Read the initial cell locations from the ordered edge P2 keys, not deformed x.
    with np.load(path / doc["bundle"]["record"]["path"]) as a:
        coords = a["field_0_coordinates"]
    ids = (coords[:, 1] == 0) & (coords[:, 3] == 0) & (coords[:, 4] == 0)
    x = np.sort(coords[ids, 0]).astype(float)
    x = 175 * x[::2] / x.max()
    np.testing.assert_array_equal(np.sort(keys), np.arange(2 * (len(x) - 1)))
    rows = []
    for j, (left, right) in enumerate(zip(x[:-1], x[1:], strict=True)):
        select = keys // 2 == j
        rows.append(
            dict(
                left_mm=left,
                right_mm=right,
                thickness_range_mm=[thickness[select].min(), thickness[select].max()],
                M_N=m[select].mean(),
                sigma_t_MPa=stress[select].mean(axis=(0, 1)).tolist(),
                peeq=ep[select].mean(axis=(0, 1)).tolist(),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    print(json.dumps(audit(p.parse_args().checkpoint), indent=2))
