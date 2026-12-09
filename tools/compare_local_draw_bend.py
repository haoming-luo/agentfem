"""Summarize the paired local replay, with parent interpolation error kept separate."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from audit_draw_bend_contact import read
from audit_draw_bend_section import audit


def records(path):
    result = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["stroke"] in result:
            raise ValueError("Repeated output station.")
        vals = [
            *r["moment"],
            *r["arc_deg"],
            r["arc_slip_area_mm3"],
            r["active_ref_area"],
        ]
        if len(r["moment"]) != 3 or not np.isfinite(vals).all():
            raise ValueError("Incomplete local output station.")
        result[r["stroke"]] = r
    return result


def compare(root, coarse, fine, ignore_preroll=False):
    control, candidate = records(coarse), records(fine)
    if ignore_preroll and control:
        candidate = {k: v for k, v in candidate.items() if k >= min(control)}
    if not control or control.keys() != candidate.keys():
        raise ValueError("Compare complete runs on identical saved stations.")
    mapping = writer = None
    for s in sorted(control):
        if control[s]["mesh"] != "parent" or candidate[s]["mesh"] != "fine":
            raise ValueError(
                "Expected original and refined mesh outputs, in that order."
            )
        path = root / f"stroke-{s:g}"
        full, mapping, _ = read(path, mapping, None)
        sections = audit(path)
        local, new = control[s], candidate[s]
        row = {"stroke_mm": s}
        for key in ("area_mm2", "slip_mm3", "min_angle_deg", "max_angle_deg"):

            def get(r, key=key):
                if key == "area_mm2":
                    return r["active_ref_area"]
                if key == "slip_mm3":
                    return r["arc_slip_area_mm3"]
                return r["arc_deg"][int(key == "max_angle_deg")]

            row[key + "_coarse"] = get(local)
            row[key + "_fine"] = get(new)
        row["area_mm2_original"] = full["arc_area_mm2"]
        for j, lo in enumerate((30, 35, 40)):
            selected = [
                r
                for r in sections
                if r["left_mm"] >= lo - 1e-7 and r["right_mm"] <= lo + 5 + 1e-7
            ]
            ref = np.average(
                [r["M_N"] for r in selected],
                weights=[r["right_mm"] - r["left_mm"] for r in selected],
            )
            for tag, value in (
                ("original", ref),
                ("coarse", local["moment"][j]),
                ("fine", new["moment"][j]),
            ):
                row[f"M_{lo}_{lo + 5}_{tag}_N"] = value
        if writer is None:
            writer = csv.DictWriter(sys.stdout, row.keys())
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "coarse", "fine"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--ignore-preroll", action="store_true")
    a = cli.parse_args()
    compare(a.root, a.coarse, a.fine, a.ignore_preroll)
