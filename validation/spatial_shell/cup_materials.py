# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare two audited Q1 runs differing only in the choice of yield locus."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .cup_diagnostics import diagonal, diagonal_profile
from .cup_figures import digest
from .figure_templates import CYAN, GOLD, MUTED, PANEL, TEXT, axes, canvas
from .square_cup import EXPERIMENT, audit, require


def fingerprint(root, name):
    path = root.parents[1] / "case.py"
    data = json.loads((root / "result.json").read_text())
    sha = data["scientific_inputs"]["record"]["case"]["sha256"]
    require(sha == digest(path), "Project case changed after the solve")
    code = path.read_text()
    token = f'YIELD_MODEL = "{name}"'
    require(code.count(token) == 1, f"Expected one {name} assignment")
    return code.replace(token, "YIELD_MODEL = <law>")


def compare(hill, barlat, out):
    require(
        fingerprint(hill, "Hill48") == fingerprint(barlat, "Barlat89"),
        "Only the yield law may differ",
    )
    out.mkdir(exist_ok=True, parents=True)
    record = {}
    fig = canvas(
        "Diagonal draw-in at equal punch travel",
        "NUMISHEET '93   /   40 mm",
        "Same mesh, tools, clamp force and hardening.  Experimental interval at 40 mm only.  Metals 12 (2022), Table 1.",
    )
    ax = axes(fig, xlabel="Punch travel (mm)", ylabel="Diagonal draw-in (mm)")
    for name, root, color in (("Hill48", hill, GOLD), ("Barlat89", barlat, CYAN)):
        data = audit(root)
        with h5py.File(root / "results.h5") as h:
            x, cells = (h["Mesh"][k][:] for k in ("ReferenceGeometry", "Topology"))
            history = []
            for key in sorted(h["Frames"]):
                frame = h["Frames"][key]
                u = frame["Point/U"][:]
                travel = frame.attrs["coordinate"] - 1.0
                if travel >= 0.0:
                    history.append((travel, diagonal(x, u, cells)["draw_mm"]))
        geom = diagonal(x, u, cells, order=24)
        dd = data["draw_in_mm"]["Dd"]
        np.testing.assert_allclose(
            [geom["draw_mm"], history[-1][1]], dd["value"], atol=1.0e-8, rtol=0.0
        )
        r, logt = diagonal_profile(x, u, cells)
        data.update(
            diagonal=geom,
            OC_initial_mm=r.tolist(),
            OC_log_thickness=logt.tolist(),
            sha256={
                k: digest(root / k)
                for k in ("result.json", "results.h5", "results.xdmf")
            },
        )
        record[name] = data
        ax.plot(
            *np.asarray(history).T,
            color=color,
            linewidth=2.4,
            label=f"{name}    {dd['value']:.3f} mm",
        )
    lo, hi = EXPERIMENT["Dd"]
    ax.plot(
        [40.0, 40.0],
        [lo, hi],
        color=TEXT,
        lw=2.2,
        marker="_",
        ms=10,
        label=f"Experiment    {lo:.2f}–{hi:.2f} mm",
    )
    ax.set_xlim(0.0, 41.0)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=TEXT, loc="upper left")
    plot = out / "diagonal.png"
    fig.savefig(plot, dpi=200)
    record["figure_sha256"] = digest(plot)
    (out / "comparison.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hill", type=Path)
    parser.add_argument("barlat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.hill, args.barlat, args.output)
