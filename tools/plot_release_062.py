# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the release figures from either the CI artifact or the published CSVs."""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors, font_manager
import numpy as np


def load(root):
    if (root / "stokes.csv").is_file():
        # Git may check the tables out with CRLF on Windows.
        for name, digest in (
            ("stokes.csv", "79f44383f7deeb234c7ca1d096fbf97665aceee5de47c6b6a33c628f80d1da12"),
            ("stokes-errors.csv", "6dfc03fd786fdde3dc9104ea606e6aed7c0e2fe80ce2109e5c306aee6f9aeb8b"),
        ):
            if sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
                raise ValueError(f"Unexpected release table: {name}")
        nodes = np.genfromtxt(root / "stokes.csv", delimiter=",", skip_header=1).reshape(65, 65, 5)
        errors = np.loadtxt(root / "stokes-errors.csv", delimiter=",", skiprows=1, usecols=(1, 2))
        return nodes[:, :, 2:4], nodes[::2, ::2, 4], errors.T
    # The mixed validation also exports other fields. Pin the order and the actual samples.
    for name, digest in (
        ("mixed.npy", "09e722188ef90ad27cb69e17c7771d94f18e916637e0b6655458f6a0a953c372"),
        ("mixed.json", "5bb19429517a87e0085d1759e595623ea00256c3a87b5a275600383060e338d4"),
    ):
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Expected pde-windows-2025 from run 52061871789.")
    measures = json.loads((root / "mixed.json").read_text())
    values = np.load(root / "mixed.npy", allow_pickle=False)
    block = 2*65**2 + 33**2
    data = values[block:2*block]  # velocity / pressure follow the vector-scalar pair
    return (data[:2*65**2].reshape(65, 65, 2), data[2*65**2:].reshape(33, 33),
            np.array([measures["stokes"][-1][:2], measures["wrong_sign"][:2]]))


INK, PAPER, CYAN, MIST, AMBER = "#06090E", "#F5F8FC", "#61DAFF", "#ABBACB", "#FFAD73"


def canvas(dark):
    fig = plt.figure(figsize=(12, 6.3), facecolor=INK if dark else PAPER)
    fg = PAPER if dark else INK
    small = MIST if dark else "#425E73"
    def label(x, y, s, pts, color=fg, bold=False, **kw):
        return fig.text(x/1200, 1-y/630, s, fontsize=pts, color=color,
                        weight="bold" if bold else "normal", va="center", **kw)
    label(54, 57, "AgentFEM", 21, bold=True)
    label(216, 59, "0.6.2   /   Preview", 11, small)
    return fig, label


def fields(v, p, dest):
    fig, label = canvas(True)
    label(54, 161, "FINITE ELEMENT ANALYSIS", 11, CYAN, True)
    label(52, 228, "Custom equations.", 38, bold=True)
    label(52, 296, "Verifiable fields.", 38, bold=True)
    label(55, 379, "Write the physics in Python.", 18, MIST)
    label(55, 416, "Check each field independently.", 18, MIST)
    label(55, 548, "Windows   /   Linux   /   macOS", 13, PAPER, True)
    label(55, 580, "agentfem.com", 12, MIST)
    x = np.linspace(0, 1, 65)
    axis = fig.add_axes([640/1200, 92/630, 480/1200, 480/630])
    cmap = colors.LinearSegmentedColormap.from_list("pressure",
        ["#4CBBF9", "#27659E", "#101D32", "#873F40", AMBER], N=512)
    image = axis.pcolormesh(x[::2], x[::2], p, shading="gouraud", vmin=-1, vmax=1, cmap=cmap)
    axis.streamplot(x, x, *np.moveaxis(v, -1, 0), density=1.3,
                    linewidth=.96, color="#d1f2ff", arrowsize=1.22,
                    maxlength=5, broken_streamlines=False,
                    start_points=np.column_stack((np.linspace(.026,.468,13),np.full(13,.5))))
    axis.set_axis_off()
    fig.colorbar(image, cax=fig.add_axes([640/1200, 61/630, 480/1200, 7/630]),
                 orientation="horizontal", ticks=[]).outline.set_visible(False)
    label(640, 597, "−1", 11)
    label(880, 597, "Pressure   /   dimensionless", 11, MIST, ha="center")
    label(1120, 597, "+1", 11, ha="right")
    label(640, 32, "Velocity streamlines    ·    Stokes flow    /    P2–P1", 12, MIST)
    fig.savefig(dest / "AgentFEM-fields.png", dpi=200)
    plt.close(fig)


def checks(errors, dest):
    fig, label = canvas(False)
    ink, accent, warn = "#405E73", "#0B6D82", "#A33F2A"
    label(52, 141, "Both models converge. Only one passes.", 32, bold=True)
    label(55, 193, "A sign change in the coupling term leaves the velocity error virtually unchanged.", 16, ink)
    label(56, 261, "STOKES FLOW   /   P2–P1", 11, ink, True)
    for i, name in enumerate(("Velocity", "Pressure")):
        y = 330 + i*94
        label(55, y, name, 20, bold=True)
        label(55, y+31, "Absolute L² error", 12, ink)
    for j, (x, name) in enumerate(((402, "Model"),(679, "Reversed sign"),(956, "Error limit"))):
        label(x, 261, name.upper(), 11, ink, True)
        for i, limit in enumerate((6.e-5,1.5e-4)):
            value = limit if j == 2 else errors[j,i]
            y = 330 + i*94
            c = ink if j == 2 else accent if value < limit else warn
            number = f"{value:.3g}"
            if value < .01:
                base, exp = f"{value:.2e}".split("e")
                number = f"{float(base):g} × 10" + str(int(exp)).translate(
                    str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
            label(x, y, number, 22, c, True)
            if j < 2:
                label(x, y+31, "PASS" if value < limit else "FAIL", 11, c, True)
    for y in (283, 391, 485):
        fig.add_artist(plt.Line2D([.045,.947],[1-y/630]*2, color="#CAD6E0", lw=.8))
    label(55, 528, "Unit square  /  32 × 32 triangular grid  /  Manufactured solution  /  Dimensionless", 13, ink)
    label(55, 579, "AgentFEM    ·    Windows native    /    Run 52061871789    /    validation/portability/mixed_equations.py", 11, ink)
    fig.savefig(dest / "AgentFEM-checks.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.artifact.resolve() == args.destination.resolve():
        parser.error("Choose an output directory separate from the inputs.")
    if any(f.name == "Helvetica Neue" for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Helvetica Neue"
    args.destination.mkdir(exist_ok=True, parents=True)
    v, p, errors = load(args.artifact)
    fields(v, p, args.destination)
    checks(errors, args.destination)
    with (args.destination / "stokes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y", "u_x", "u_y", "p"))
        for j, i in np.ndindex(v.shape[:2]):
            writer.writerow((i/64, j/64, *v[j, i], p[j//2, i//2] if j%2 == i%2 == 0 else ""))
