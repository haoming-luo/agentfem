"""Map official 5 m/s Fig. 4 to punch travel. SI reference, N–mm checkpoints.

The Explicit hard-contact curve is an independent forming diagnostic, not
the softened Standard benchmark. Never use the figure as a new material law.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def travel_mm(total_seconds):
    phase = np.clip((total_seconds - 0.001) / 0.014, 0.0, 2.0)
    u = min(phase, 2.0 - phase)
    d = 70.0 * u**4 * (2.5 - 3 * u + u * u)
    return d if phase <= 1 else 70.0 - d


def source_energies(rgb, s):
    # Terminal plateau is visible even though the last few image columns
    # are clipped. Markers span several pixels: use adjacent color samples.
    t = (
        brentq(lambda v: travel_mm(v) - s, 0.001, 0.029)
        if 0 < s < 70
        else (0.001 if s == 0 else 0.0285)
    )
    x = round(290.0 + 43 * (1000 * t) / 4)
    g = rgb[93:403, max(291, x - 2) : min(599, x + 3)]

    def energy(color):
        yy, xx = np.where(np.all(g == color, axis=2))
        if not len(yy):
            return None
        rows = [np.median(yy[xx == v]) + 93 for v in np.unique(xx)]
        return float((402.0 - np.median(rows)) * 10.0 / 269.0)

    return [energy(k) for k in [(255, 0, 0), (0, 255, 0), (255, 127, 0)]]


def plastic_work_density(eq, tab, sy):
    tab = np.asarray(tab)
    sy = np.asarray(sy)
    integral = np.r_[0.0, np.cumsum(np.diff(tab) * (sy[1:] + sy[:-1]) / 2)]
    idx = np.maximum(np.searchsorted(tab, eq, side="right") - 1, 0)
    return integral[idx] + 0.5 * (sy[idx] + np.interp(eq, tab, sy)) * (eq - tab[idx])


def stored_sheet(path, material_cut=None):
    # Direct mechanical quantities from the actual layers: log elastic
    # energy and the integral of the tabulated yield stress against PEEQ.
    if __package__:
        from .audit_draw_bend_free_section import material_edges
    else:
        from audit_draw_bend_free_section import material_edges
    doc = json.loads((path / "shell.json").read_text())
    edge, _ = material_edges(path, doc)
    with np.load(path / doc["section"]["path"]) as a:
        ident = json.loads(str(a["identity"]))
        mat = ident["materials"]
        h = ident["material_state_schema"]["thickness"]
        weights = np.diff(edge)[a["cell_keys"] // 2] * 5.0 / 6.0
        if material_cut:
            lo, hi = material_cut
            if not all(np.any(np.isclose(edge, b)) for b in (lo, hi)) or hi <= lo:
                raise ValueError(
                    "Cut boundaries must be ordered and align with parent cells."
                )
            center = 0.5 * (edge[1:] + edge[:-1])
            weights *= ((center >= lo) & (center < hi))[a["cell_keys"] // 2]
        F = a["F"]
        z, w = np.polynomial.legendre.leggauss(5)
        tab = np.array(mat["plastic_strain"])
        sy = np.array(mat["yield_stress"])
        E, nu = mat["young"], mat["poisson"]
        elastic = plastic = 0.0
        for j, wj in enumerate(w * h / 2):
            fp = a[f"layer_{j}_plastic_deformation_gradient"]
            eq = a[f"layer_{j}_equivalent_plastic_strain"]
            e = np.log(np.linalg.svd(F[:, :, j] @ np.linalg.inv(fp), compute_uv=False))
            W = (
                E
                / (2 * (1 + nu))
                * np.sum((e - e.mean(axis=-1, keepdims=True)) ** 2, axis=-1)
                + E / (6 * (1 - 2 * nu)) * e.sum(axis=-1) ** 2
            )
            P = plastic_work_density(eq, tab, sy)
            elastic += wj * (weights @ W.sum(axis=1))
            plastic += wj * (weights @ P.sum(axis=1))
    return float(elastic / 1000), float(plastic / 1000)


def compare(image, paths, stations):
    from PIL import Image

    if (
        hashlib.sha256(image.read_bytes()).hexdigest()
        != "068101dba148e62a0fcf78cbce2b88f2c61f2b2f9ce6b5483049f31946263d31"
    ):
        raise ValueError("Unknown figure; check the image calibration.")
    with Image.open(image) as im:
        rgb = np.asarray(im.convert("RGB"))
    for stroke in stations:
        path = paths[stroke]
        with np.load(path / "tools.npz") as f:
            work = float(f["work"].sum() / 1000)
            fd = float(f["friction_loss"] / 1000)
        wk, fr, ie = source_energies(rgb, stroke)
        elastic, plastic = stored_sheet(path)
        yield dict(
            stroke_mm=stroke,
            explicit_plot_work_J=wk,
            explicit_plot_friction_J=fr,
            explicit_plot_internal_J=ie,
            computed_work_J=work,
            computed_friction_J=fd,
            computed_layer_elastic_J=elastic,
            computed_layer_plastic_J=plastic,
            computed_work_minus_friction_J=work - fd,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", type=Path)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument(
        "--stroke", type=float, nargs="+", default=[10, 20, 30, 40, 50, 60, 70]
    )
    a = p.parse_args()
    paths = {float(f.name[7:]): f for r in a.roots for f in r.glob("stroke-*")}
    writer = None
    for row in compare(a.figure, paths, a.stroke):
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=row.keys(), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)
