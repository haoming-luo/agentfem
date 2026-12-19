# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Matched directional and normal anisotropy checks for NUMISHEET '93."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .cup_diagnostics import diagonal
from .cup_figures import digest
from .cup_materials import fingerprint
from .square_cup import audit, gauges, measure, require

# ter Haar, §6.4.4, Table 6.3. Mean changes in distance from the Z axis.
# https://ris.utwente.nl/ws/portalfiles/portal/6079817/thesis_R_ter_Haar.pdf#page=131
MEAN = {15: [6.17, 6.12, 3.24], 40: [27.96, 27.95, 15.36]}
DIRECTIONAL = "    ratios = dict(r0=1.79, r45=1.51, r90=2.27)"
NORMAL = """    r_bar = (1.79 + 2*1.51 + 2.27)/4
    ratios = dict(r0=r_bar, r45=r_bar, r90=r_bar)"""


def station(x, u, stroke):
    projected = measure(x, u)
    targets, delta = gauges(x, u)
    current = (targets + delta)[:, :2]
    radial = np.linalg.norm(targets[:, :2], axis=1) - np.linalg.norm(current, axis=1)
    return dict(
        projection_mm=projected,
        radial_mm=radial.tolist(),
        radial_minus_mean_mm=(radial - MEAN[stroke]).tolist(),
    )


def read(root):
    run = audit(root)
    points = {}
    with h5py.File(root / "results.h5") as h:
        x = h["Mesh/ReferenceGeometry"][:]
        for frame in h["Frames"].values():
            stroke = float(frame.attrs["coordinate"]) - 1
            if stroke in MEAN:
                u = frame["Point/U"][:]
                points[int(stroke)] = station(x, u, int(stroke))
                if stroke == 40:
                    run["diagonal"] = diagonal(x, u, h["Mesh/Topology"][:], order=24)
    require(points.keys() == MEAN.keys(), "Missing 15 or 40 mm field frame")
    for k, v in run["draw_in_mm"].items():
        np.testing.assert_allclose(
            points[40]["projection_mm"][k], v["value"], rtol=0.0, atol=1.0e-8
        )
    np.testing.assert_allclose(
        run["diagonal"]["draw_mm"],
        run["draw_in_mm"]["Dd"]["value"],
        rtol=0,
        atol=1.0e-8,
    )
    run["stations"] = points
    run["sha256"] = {
        p: digest(root / p) for p in ("results.h5", "results.xdmf", "result.json")
    }
    run["sha256"]["case.py"] = digest(root.parents[1] / "case.py")
    return run


def compare(directional, normal):
    # Freeze the physical inputs, integration and numerical controls of the public case.
    source = (
        Path(__file__).resolve().parents[2] / "examples/numisheet93_square_cup/case.py"
    )
    template = source.read_text().replace(
        'YIELD_MODEL = "Hill48"', "YIELD_MODEL = <law>"
    )
    original = fingerprint(directional, "Barlat89")
    grids = [
        n
        for n in (28, 42, 70)
        if original == template.replace("build(n=28,", f"build(n={n},")
    ]
    require(
        len(grids) == 1 and original.count(DIRECTIONAL) == 1,
        "Expected reference directional case",
    )
    require(
        original.replace(DIRECTIONAL, NORMAL) == fingerprint(normal, "Barlat89"),
        "Only the specified normal anisotropy replacement is allowed",
    )
    pair = {"directional": read(directional), "normal": read(normal)}
    require(
        all(r["quarter_cells"] == grids[0] ** 2 for r in pair.values()),
        "Wrong mesh size",
    )
    return dict(quarter_n=grids[0], experimental_radial_means_mm=MEAN, **pair)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directional", type=Path)
    parser.add_argument("normal", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.directional, args.normal), indent=2, allow_nan=False))
