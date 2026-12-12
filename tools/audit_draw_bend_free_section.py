"""Independent load-free planar strip from the five plastic stretches at full stroke.

No global FE assembly, tool forces, or target angles. Frozen plastic strain,
plane strain across the width, traction-free thickness, unsheared directors.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def natural_section(eigenstrain, z, w, *, modulus):
    """Solve N=M=0 using axial nominal stress E'*(log(lambda)-e*)/lambda."""
    e = np.asarray(eigenstrain, float)
    z, w = np.asarray(z, float), np.asarray(w, float)
    basis = np.column_stack((np.ones_like(z), z))
    q = np.zeros((*e.shape[:-1], 2))
    q[..., 0] = 1.0
    for _ in range(15):
        stretch = q @ basis.T
        if np.any(stretch <= 0):
            raise ValueError("Invalid layer stretch during free section solve.")
        elastic = np.log(stretch) - e
        p = modulus * elastic / stretch
        residual = (p * w) @ basis
        if np.max(np.abs(residual)) < 1e-8:
            return q
        k = modulus * (1 - elastic) / stretch**2
        J = np.einsum("...j,j,ji,jk->...ik", k, w, basis, basis)
        q -= np.linalg.solve(J, residual[..., None])[..., 0]
    raise RuntimeError("Load-free fiber resultants did not converge.")


def free_from_plastic(fp, mat, thickness):
    z, w = (x * thickness / 2 for x in np.polynomial.legendre.leggauss(fp.shape[-3]))
    vals, V = np.linalg.eigh(fp.swapaxes(-1, -2) @ fp)
    H = (V * (0.5 * np.log(vals))[..., None, :]) @ V.swapaxes(-1, -2)
    q = natural_section(
        H[..., 0, 0] + mat["poisson"] * H[..., 1, 1],
        z,
        w,
        modulus=mat["young"] / (1 - mat["poisson"] ** 2),
    )
    return q, H, z


def material_edges(path, doc, *, with_director=False):
    with np.load(path / doc["bundle"]["record"]["path"]) as f:
        k = f["field_0_coordinates"]
        u = f["field_0_values"].ravel()

    def ids(c):
        i = np.flatnonzero((k[:, 1] == 0) & (k[:, 3] == 0) & (k[:, 4] == c))
        return i[np.argsort(k[i, 0])]

    ix, iz = ids(0), ids(2)
    np.testing.assert_array_equal(k[ix, :3], k[iz, :3])
    ref = k[ix, 0].astype(float) * 175.0 / k[ix, 0].max()
    np.testing.assert_allclose(ref[1::2], 0.5 * (ref[:-2:2] + ref[2::2]), atol=1e-6)
    center = np.column_stack(((ref + u[ix])[1::2], u[iz][1::2]))
    if with_director:
        ir = np.flatnonzero((k[:, 1] == 0) & (k[:, 3] == 1) & (k[:, 4] == 1))
        ir = ir[np.argsort(k[ir, 0])]
        np.testing.assert_array_equal(k[ir, :3], k[ix[1::2], :3])
        return ref[::2], center, np.column_stack((np.sin(u[ir]), np.cos(u[ir])))
    return ref[::2], center


def section_diagnostics(path):
    doc = json.loads((path / "shell.json").read_text())
    with np.load(path / doc["section"]["path"]) as f:
        order = np.argsort(f["cell_keys"])
        np.testing.assert_array_equal(f["cell_keys"][order], np.arange(len(order)))
        F = f["F"][order]
        fp = np.stack(
            [f[f"layer_{i}_plastic_deformation_gradient"][order] for i in range(5)],
            axis=2,
        )
        identity = json.loads(str(f["identity"]))
    mat = identity["materials"]
    h = identity["material_state_schema"]["thickness"]
    q, H, z = free_from_plastic(fp, mat, h)
    a = F[:, :, 2, :, 0]
    t = a / np.linalg.norm(a, axis=-1)[..., None]
    b = ((F[:, :, -1, :, 0] - F[:, :, 0, :, 0]) * t).sum(axis=-1) / (z[-1] - z[0])
    edge, center, director = material_edges(path, doc, with_director=True)
    return edge, q, b, H, center, doc["path_identity"], director


def run(path):
    edge, q, b, H, _, _, _ = section_diagnostics(path)

    def integrate(v):
        assert v.shape == (2 * (len(edge) - 1), 3)
        return np.r_[0.0, np.cumsum(v.reshape(-1, 6).mean(axis=1) * np.diff(edge))]

    theta = integrate(-q[..., 1])
    load_theta = integrate(-b)
    length = np.diff(integrate(q[..., 0]))
    mid = 0.5 * (theta[1:] + theta[:-1])
    arc = length * np.sinc(np.diff(theta) / (2 * np.pi))
    profile = np.column_stack(
        (
            np.r_[0.0, np.cumsum(arc * np.cos(mid))],
            np.r_[0.0, np.cumsum(arc * np.sin(mid))],
        )
    )
    if __package__:
        from .measure_draw_bend_wall import measure_wall
    else:
        from measure_draw_bend_wall import measure_wall
    return {
        "free_flange_deg": float(np.degrees(np.interp(130, edge, theta))),
        "loaded_director_integral_deg": float(
            np.degrees(np.interp(130, edge, load_theta))
        ),
        "peak_ignored_plastic_xy_log_strain": float(abs(H[..., 0, 1]).max()),
        "free_wall": measure_wall(profile),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    print(json.dumps(run(p.parse_args().checkpoint), indent=2))
