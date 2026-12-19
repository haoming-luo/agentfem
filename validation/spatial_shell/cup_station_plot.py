# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Plot all three paired quarter meshes, including every miss."""

import argparse
from pathlib import Path
import json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .square_cup import EXPERIMENT, require
from .figure_templates import canvas, CYAN, GOLD, MUTED, TEXT


def render(records, output):
    require(
        [pair["quarter_n"] for pair in records] == [28, 42, 70],
        "Expected 28, 42 and 70 in order",
    )
    fig = canvas(
        "Square cup draw-in by mesh and material assumption",
        "NUMISHEET ’93   /   MILD STEEL   /   40 mm STROKE",
        "Barlat–Lian, m = 6.  Same hardening, tools, friction and holder force.  Intervals from Metals 12 (2022), Table 1.",
    )
    groups = [
        ("Measured r₀, r₄₅, r₉₀", GOLD, "o", "directional"),
        ("Mean r = 1.77", CYAN, "s", "normal"),
    ]
    fig.legend(
        handles=[
            Line2D([0], [0], lw=2, marker=g[2], label=g[0], color=g[1]) for g in groups
        ]
        + [Patch(facecolor="#284461", label="Experimental range")],
        loc="center",
        bbox_to_anchor=(0.50, 0.712),
        ncol=3,
        frameon=False,
        labelcolor=TEXT,
        fontsize=13,
    )
    for j, (key, (lo, hi)) in enumerate(EXPERIMENT.items()):
        ax = fig.add_axes([0.067 + 0.31 * j, 0.22, 0.245, 0.371], facecolor="#11253d")
        ax.set_title(
            ["Rolling   /   Dx", "Transverse   /   Dy", "Diagonal   /   Dd"][j],
            color=TEXT,
            pad=12,
            fontsize=14,
            weight="bold",
        )
        ax.axhspan(lo, hi, color="#284461")
        for y in (lo, hi):
            ax.axhline(y, color="#bcd1e8", ls="--", lw=0.85)
        for label, color, marker, mode in groups:
            vals = [row[mode]["draw_in_mm"][key]["value"] for row in records]
            lower, upper = (26.45, 30.47) if j != 2 else (14.42, 17.17)
            require(
                all(lower <= val <= upper for val in vals),
                "Refusing to clip a draw-in value",
            )
            ax.plot(np.arange(len(vals)), vals, marker=marker, lw=2, color=color, ms=7)
            ax.annotate(
                f"{vals[-1]:.3f}",
                (len(vals) - 1, vals[-1]),
                xytext=(9, 0),
                textcoords="offset points",
                fontsize=11,
                va="center",
                color=color,
                weight="bold",
            )
        ax.set_xlim(-0.2, 2.88)
        ax.set_ylim(lower, upper)
        ax.set_yticks([lo, hi, 30.3 if j != 2 else 17.0])
        ax.set_xticks(range(3), ["28 × 28", "42 × 42", "70 × 70"])
        ax.tick_params(length=0, labelsize=11, pad=7, colors=MUTED)
        ax.spines[:].set_visible(False)
    fig.text(
        0.5,
        0.105,
        "Quarter mesh   /   Draw-in in mm",
        fontsize=12,
        color=MUTED,
        ha="center",
    )
    fig.savefig(output, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_text()), args.output)
