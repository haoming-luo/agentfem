# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build English L5 plots and a digest record from one completed run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from .cup_diagnostics import diagonal, diagonal_profile, edge_intersection
from .figure_templates import canvas, intervals, mesh_map, traces
from .square_cup import STAGES, audit, histories


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def render(root, out):
    report = audit(root)
    rows = histories(root)
    out.mkdir(exist_ok=True, parents=True)
    series = "NUMISHEET '93     /     SQUARE CUP     /     40 mm"
    with h5py.File(root/"results.h5") as h:
        x, cells = (h["Mesh"][k][:] for k in ("ReferenceGeometry", "Topology"))
        paths = []
        for key in sorted(h["Frames"]):
            frame = h["Frames"][key]
            u = frame["Point/U"][:]
            paths.append(diagonal(x, u, cells))
        strain = np.maximum.reduce([frame[f"Cell/equivalent_plastic_strain_SP{i}"][:] for i in range(1, 6)])
    gauges = report["draw_in_mm"]
    np.testing.assert_allclose(paths[-1]["draw_mm"], gauges["Dd"]["value"], atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(paths[-1]["path_mm"], diagonal(x, u, cells, order=24)["path_mm"],
                               atol=1.e-8, rtol=0.)
    fig = canvas("Draw-in at full stroke", series,
                 "Ranges from Metals 12 (2022), Table 1.   Independent row scales.   Diagonal = corner projection.")
    intervals(fig, [(label, *gauges[k]["experiment"], gauges[k]["value"])
                    for k, label in zip(("Dx", "Dy", "Dd"), ("Rolling", "Transverse", "Diagonal"))], "mm")
    fig.savefig(out/"01-draw-in.png", dpi=200)
    stroke = [-r["tools"]["punch"]["translation"][2] for r in rows[1:]]
    fig = canvas("Where the diagonal draw-in comes from", series,
                 "Original centre-to-corner line.   Projected length lost to shape minus material extension equals draw-in.")
    traces(fig, stroke, {name: [p[key] for p in paths[1:]]
                         for name, key in [("Projection loss", "projection_loss_mm"),
                                           ("Extension", "extension_mm"), ("Draw-in", "draw_mm")]},
           xlabel="Punch stroke (mm)", ylabel="Length (mm)")
    fig.savefig(out/"02-diagonal.png", dpi=200)
    fig = canvas("Forming loads", series,
                 "Four times the quarter-model Z force on the blank.   Punch and holder signs reversed.   Seating excluded.")
    traces(fig, stroke, {label: [sign*.004*r["tools"][name]["resultant"]["force"][2] for r in rows[1:]]
                         for label, name, sign in [("Punch", "punch", -1), ("Holder", "holder", -1),
                                                   ("Die", "die", 1)]},
           xlabel="Punch stroke (mm)", ylabel="Force (kN)")
    fig.savefig(out/"03-loads.png", dpi=200)
    fig = canvas("Plastic strain in the formed sheet", series,
                 "Under load.   1× deformation.   Quarter symmetry.   Viewed from below.   Cell maximum over five section points.")
    signs = np.array([[1,1,1], [1,-1,1], [-1,1,1], [-1,-1,1]])
    full = np.vstack([(x+u)*v for v in signs])
    mesh_map(fig, full, np.vstack([cells+i*len(x) for i in range(4)]), np.tile(strain,4),
             label="Equivalent plastic strain", limits=(0., 1.), elevation=-29.)
    fig.savefig(out/"04-strain.png", dpi=200)
    r, logt = diagonal_profile(x, u, cells)
    # Approximate readings along OC from ter Haar (1996), fig. 6.27,
    # experimental mean curve. No interpolation across the clipped minimum.
    ref_r = [30., 38., 46., 50., 54., 60., 66., 72., 78.]
    ref_e = [-.047, -.119, -.132, -.130, -.112, .038, .063, .080, .024]
    fig = canvas("Local thinning along the diagonal", series,
                 "Cell-centre estimate from area stretch.   Symbols read from ter Haar, Fig. 6.27.   Diagnostic only.")
    ax = traces(fig, r, {"Model": logt}, xlabel="Initial distance along OC (mm)",
                ylabel="Thickness strain")
    ax.scatter(ref_r, ref_e, color="#ffb664", zorder=4, label="Experimental mean (approx.)")
    ax.legend(loc="upper left", facecolor="#11253d", labelcolor="white")
    fig.savefig(out/"05-thinning.png", dpi=200)
    report["profile"] = dict(reference_mm=ref_r, approximate_readings=ref_e,
                             model_log_gauge_ratio=np.interp(ref_r, r, logt).tolist())
    files = ["results.h5", "results.xdmf", "result.json"] + [
        f"{stage}/{f}" for stage in STAGES for f in ("history.jsonl", "tools.json")]
    report.update(diagonal=paths[-1], edge_intersection_mm=edge_intersection(x, u),
                  inputs={f: digest(root/f) for f in files},
                  plots={p.name: digest(p) for p in sorted(out.glob("0[1-5]-*.png"))},
                  sources={p: digest(Path(__file__).with_name(p)) for p in (
                      "square_cup.py", "cup_diagnostics.py", "figure_templates.py", "cup_figures.py")})
    (out/"provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run, args.output)
