# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline, all-pairs installed comparisons; never count a negative control as a pass."""

import json
import math
from pathlib import Path
import sys


_LIMITS = {"F4_K": 1.e-9, "power_W": 1.e-9, "uy_m": 1.e-13, "mean_Pa": .01}


def _readings(report):
    values = {k: [] for k in _LIMITS}

    def take(unit, value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid reading for {unit}: {value!r}")
        values[unit].append(value)

    for rule in ("full", "surf"):
        for load in ("convection", "flux", "source"):
            row = report["ther3"][rule][load]
            take("F4_K", row["installed_F4_C"])
            take("power_W", row["installed_W"])
            target = {"convection": 100., "flux": 11.2, "source": 10.36}[load]
            if abs(row["installed_F4_C"] / target - 1.) > .012:
                raise ValueError(f"Changed F4 verdict: {rule}/{load}")
            if load == "convection" and abs(row["installed_W"] / 4500. - 1.) <= 1.e-9:
                raise ValueError("Lost nonmatching-interface power control")

    # Earlier receipts predate this independent, opt-in interface control.
    if "trace_controls" in report["ther3"]:
        controls = report["ther3"]["trace_controls"]
        for kind in ("affine", "split", "surf_affine"):
            for load, top, power in (("flux", 11.2, 60.), ("convection", 100., 4500.)):
                if kind == "surf_affine" and load == "flux":
                    continue
                item = controls[kind+"_"+load]
                take("F4_K", item["F4_C"])
                take("power_W", item["power_W"])
                take("F4_K", item["max_error_K"])
                if (abs(item["F4_C"]-top) > 1.e-9 or abs(item["power_W"]-power) > 1.e-9
                        or not 0 <= item["max_error_K"] <= 1.e-9):
                    raise ValueError(f"Incorrect trace control: {kind}/{load}")

    def observe(row, nu, expected, mixed=False):
        uy, peak = row["uy_m"], row["peak_Pa"]
        take("uy_m", uy)
        take("mean_Pa", peak)
        if mixed:
            take("mean_Pa", row["minimum_Pa"])
            if row["minimum_Pa"] > peak:
                raise ValueError("Reversed pressure extrema")
        # Maximum signed three-dimensional mean, not the largest absolute value.
        target = 100.**2 * 1.e5 * .001 * 2*(1+nu) / 2.e11
        checks = (abs(uy/target - 1.) < .30, abs(peak/1.e5 + 1.) < .20)
        if checks != expected:
            raise ValueError(f"Changed physical verdict: {nu}, {checks}, expected {expected}")

    for block, held in ((report, True), (report["alternating"], False)):
        observe(block["testICT3"], .485, (True, True))
        observe(block["limitT3"], .4999, (held, False))

    for nu in (.485, .4999, .499999):
        series = report["mixed"][str(nu)]
        for element in ("P1_P1", "P2_P1"):
            if nu != .499999:
                observe(series[element], nu, (True, True), mixed=True)
            if nu != .485:
                for size in ("5", "10", "20", "40"):
                    row = series["refinement"][element][size]
                    if size == "10" and nu == .4999:
                        if row != series[element]:
                            raise ValueError("Inconsistent 10×10 reading")
                        continue
                    observe(row, nu, (True, True), mixed=True)
        if nu != .499999:
            exact = series["pure_deviatoric"]
            if not (0 <= exact["max_du_m"] <= 1.e-13 and 0 <= exact["max_abs_mean_Pa"] <= 1.e-4):
                raise ValueError("Quadratic deviatoric solution not reproduced")
    return values


def compare(reports):
    samples = [_readings(r) for r in reports]
    if len(samples) < 2:
        raise ValueError("Provide at least two installed reports.")
    spreads = {}
    for unit, limit in _LIMITS.items():
        columns = zip(*(s[unit] for s in samples), strict=True)
        spread = max(max(x) - min(x) for x in columns)
        if spread > limit:
            raise ValueError(f"Installed {unit} spread {spread:g} exceeds {limit:g}")
        spreads[unit] = spread
    return spreads


if __name__ == "__main__":
    rows = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]]
    print(json.dumps(compare(rows), allow_nan=False))
