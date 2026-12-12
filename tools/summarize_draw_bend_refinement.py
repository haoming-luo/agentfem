"""Summarize accepted local stations without averaging away sign changes."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def summarize(root, stream):
    runs = [
        ("original", "original-mesh.jsonl"),
        ("1mm", "fine-mesh.jsonl"),
        ("1mm-early", "fine-shallow-start.jsonl"),
        ("0.5mm", "half-from10.jsonl"),
    ]
    rows = []
    for label, filename in runs:
        records = [json.loads(s) for s in (root / filename).read_text().splitlines()]
        selected = [r for r in records if 15 <= r["stroke"] <= 17]
        if [r["stroke"] for r in selected] != [15, 16, 17]:
            raise ValueError(f"{label}: missing or duplicate station")
        for r in selected:
            if label == "0.5mm" and r["max_axial_spacing_mm"] != 0.5:
                raise ValueError("Unexpected finest spacing")
            data = [
                *r["arc_deg"],
                r["active_ref_area"],
                r["arc_slip_area_mm3"],
                *r["moment"],
            ]
            if len(data) != 7 or not all(map(math.isfinite, data)):
                raise ValueError(f"{label}: invalid diagnostic")
            rows.append([label, r["stroke"], *data])
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        [
            "mesh",
            "stroke_mm",
            "first_deg",
            "last_deg",
            "area_mm2",
            "slip_area_preceding_1mm_mm3",
            "M30_35_N",
            "M35_40_N",
            "M40_45_N",
        ]
    )
    w.writerows(rows)


def reversal_summary(root, stream):
    """Compare the same material and punch stations; never fill missing stations."""
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        [
            "case",
            "stroke_mm",
            "turn_45_50_deg",
            "turn_40_45_deg",
            "turn_35_60_deg",
            "M45_50_N",
            "die_arc_mm2",
            "max_punch_face_overlap_mm",
        ]
    )
    runs = [
        ("parent-face", "face", 5.0),
        ("parent-half-step", "halfstep", 5.0),
        ("fine-face", "face-fine", 1.0),
        ("parent-lateral-penalty", "wall", 5.0),
        ("parent-pressure-dependent-slip", "slip", 5.0),
        ("parent-outboard-wrench", "load-parent", 5.0),
    ]
    for name, suffix, pitch in runs:
        rows = [
            json.loads(s)
            for s in (root / f"late-reverse30-40-{suffix}.jsonl")
            .read_text()
            .splitlines()
        ]
        if [r["stroke"] for r in rows] != [30 + i / 8 for i in range(1, 81)]:
            raise ValueError(f"{name}: incomplete 30–40 mm history")
        for r in rows:
            if (
                r["cut_mm"] != [35, 60]
                or r["max_axial_spacing_mm"] != pitch
                or r["contact_geometry"]
                != ("midsurface" if suffix == "load-parent" else "face")
            ):
                raise ValueError(f"{name}: incorrect cut, pitch or contact face")
            if r["stroke"] % 1:
                continue
            j = r["bin_edges_mm"].index(45)
            turn = r["free_turn_deg_by_bin"][j]
            m = r["bin_integrals_Nmm"][j] / 5.0
            if not all(map(math.isfinite, (turn, m, r["active_ref_area"]))):
                raise ValueError(f"{name}: invalid diagnostic")
            w.writerow(
                [
                    name,
                    r["stroke"],
                    turn,
                    r["free_turn_deg_by_bin"][j - 1],
                    sum(r["free_turn_deg_by_bin"]),
                    m,
                    r["active_ref_area"],
                    r.get("max_punch_straight_face_overlap_mm"),
                ]
            )


def traverse_summary(log, roots, stream):
    """Compare integrated section moment on common material, not a global angle."""
    import numpy as np

    if __package__:
        from .audit_draw_bend_free_section import material_edges
    else:
        from audit_draw_bend_free_section import material_edges
    lookup = {float(p.name[7:]): p for root in roots for p in root.glob("stroke-*")}
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        [
            "stroke_mm",
            "cut_left_mm",
            "cut_right_mm",
            "fine_integral_Nmm",
            "parent_integral_Nmm",
            "local_elastic_rotation_difference_deg",
        ]
    )
    for line in log.read_text().splitlines():
        row = json.loads(line)
        s = row["stroke"]
        if s % 5:
            continue
        path = lookup[s]
        doc = json.loads((path / "shell.json").read_text())
        edges, _ = material_edges(path, doc)
        left, right = row["cut_mm"]
        mask = (edges[:-1] >= left - 1e-7) & (edges[1:] <= right + 1e-7)
        lengths = np.diff(edges)
        np.testing.assert_allclose(
            lengths[mask].sum(), right - left, atol=1e-7, rtol=0.0
        )
        with np.load(path / doc["section"]["path"]) as a:
            order = np.argsort(a["cell_keys"])
            np.testing.assert_array_equal(a["cell_keys"][order], np.arange(len(order)))
            direction = a["F"][order][:, :, 2, :, 0]
            direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
            resultant = a["resultants"][order].reshape(*direction.shape[:2], 2, 3, 2)[
                :, :, 1, :, 0
            ]
            M = (resultant * direction).sum(axis=-1).reshape(-1, 6).mean(axis=1)
            i = json.loads(str(a["identity"]))
            mat = i["materials"]
            h = i["material_state_schema"]["thickness"]
        stiffness = mat["young"] * h**3 / (12 * (1 - mat["poisson"] ** 2))
        old = float(lengths[mask] @ M[mask])
        new = row["moment_length_integral_Nmm"]
        writer.writerow([s, left, right, new, old, np.degrees((new - old) / stiffness)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--traverse",
        nargs="+",
        type=Path,
        metavar="CHECKPOINT_ROOT",
        help="First positional argument is a local JSONL, not a directory.",
    )
    p.add_argument(
        "--reversal",
        action="store_true",
        help="Compare released turning of the 45–50 mm material band.",
    )
    args = p.parse_args()
    if args.traverse:
        traverse_summary(args.root, args.traverse, sys.stdout)
    else:
        (reversal_summary if args.reversal else summarize)(args.root, sys.stdout)
