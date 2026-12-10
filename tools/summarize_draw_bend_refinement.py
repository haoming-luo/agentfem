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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root, sys.stdout)
