# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Installed FV controls: physical verdicts, convergence orders and rejection controls."""

import csv
import json
import math
from pathlib import Path
import sys

import agentfem

# Only import validation data here, never add src/ to the installed run.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from validation.portability import verify_diamond_heat as diamond
from validation.portability import verify_mpfa_heat as mpfa
from validation.portability import verify_symmetric_heat as sym
from agentfem.finite_volume import solve_mpfa


def collect():
    rows = diamond.run()
    coarse = sym.square()
    fine = sym.bisect(*coarse)
    for name, series, limit in (
        ("equ_chaleurVF2_dirneuvfsym", [sym.plane(*coarse), sym.plane(*fine)], 0.004),
        ("equ_chaleur3D_VFSYM", [sym.solid(*sym.box(n)) for n in range(2, 13, 2)], 0.016605),
    ):
        report = sym.assess(series, limit)
        report["passed"] = all(report[k] for k in ("order_ok", "precision_ok", "correction_ok"))
        rows[name] = report
    for name in mpfa.DECKS:
        rows[name] = mpfa.run(name, solve=solve_mpfa)
    diagnostic = mpfa.run(mpfa.SQUARE, literal=False, solve=solve_mpfa)
    wrong_flux = sym.plane(*fine, flux_sign=-1)
    wrong_source = sym.solid(*sym.box(4), source_sign=-1)
    for control, limit in ((wrong_flux, 0.004), (wrong_source, 0.016605)):
        if control["second_update"] > 1.0e-5 or control["error"] < limit:
            raise AssertionError("Sign control must converge but fail the independent check.")
    return rows, dict(
        reversed_flux=wrong_flux, reversed_source=wrong_source, analytic_bottom_flux=diagnostic
    )


def measure(route):
    rows, controls = collect()
    source = Path(__file__).resolve().parents[1] / "cast3m" / "inputs.csv"
    with source.open(encoding="utf-8") as stream:
        inputs = {
            r["input"][:-6]: r["sha256"]
            for r in csv.DictReader(stream)
            if r["input"].startswith("equ_chaleur") and "VF" in r["input"]
        }
    if set(inputs) != rows.keys() or len(rows) != 10:
        raise AssertionError("Missing or untracked engineering control.")
    for key, item in rows.items():
        if item.get("deck_sha256", inputs[key]) != inputs[key]:
            raise AssertionError("Source deck differs from inventory.")
        item["deck_sha256"] = inputs[key]
    return dict(version=agentfem.__version__, route=route, problems=rows, diagnostics=controls)


def compare(paths):
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if len(reports) < 2 or len(reports[0]["problems"]) != 10:
        raise ValueError("Need two complete reports.")

    def check(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(check(value, b[k]) for k, value in a.items())
        if isinstance(a, list):
            return len(a) == len(b) and all(check(x, y) for x, y in zip(a, b))
        if isinstance(a, float):
            return type(b) is float and math.isclose(a, b, rel_tol=1.0e-8, abs_tol=1.0e-9)
        return type(a) is type(b) and a == b

    for report in reports[1:]:
        for key in ("version", "problems", "diagnostics"):
            if not check(reports[0][key], report[key]):
                raise ValueError(f"Installed FV mismatch: {key}.")
    print(f"{len(reports)} reports agree on all ten physical verdicts and the controls.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        compare(sys.argv[2:])
    else:
        route, output = sys.argv[1:]
        report = measure(route)
        Path(output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        failed = [k for k, r in report["problems"].items() if not r["passed"]]
        print("Heat balances on reconstructed grids. Open criteria:", failed)
        # The mismatch is not a pass. Keep the original verdict and require
        # deliberate re-review if the literal problem changes in either direction.
        if failed != [mpfa.SQUARE]:
            raise SystemExit("Unexpected change to the physical acceptance record.")
