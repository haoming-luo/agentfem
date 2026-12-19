# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect scaled kinetic energy at accepted stations; never infer an unscaled solution."""
import argparse
import json
from pathlib import Path

import numpy as np

from agentfem.results import read_accepted_history


def inspect_inertia(run):
    report = json.loads((run/"report.json").read_text(encoding="utf-8"))
    journal = report["journal"]
    if (not isinstance(journal, dict) or report["schema"] != "agentfem.step-execution"
            or journal["path"] != "accepted-history.jsonl"
            or type(journal["records"]) is not int
            or not isinstance(journal["sha256_tip"], str)):
        raise ValueError("Expected a Step execution report with an accepted-history journal.")
    rows = read_accepted_history(run/"accepted-history.jsonl", expected_tip=journal["sha256_tip"])
    if not rows or len(rows) != journal["records"]:
        raise ValueError("Expected a nonempty journal matching the report count.")

    def values(name):
        data = [r[name] for r in rows]
        if not all(type(v) in (int, float) for v in data) or not np.isfinite(data).all():
            raise ValueError(f"Expected finite numbers for {name}.")
        return np.asarray(data, dtype=float)

    total = values("kinetic_energy")
    physical = values("physical_mass_kinetic_energy")
    added = values("added_inertia_kinetic_energy")
    work = values("external_work")
    time = values("time")
    if (np.any(np.diff(time) <= 0) or np.any(physical < 0.) or np.any(total < 0.)
            or np.any(added < -1e-12*total)
            or not np.allclose(total, physical+added, rtol=1e-12, atol=0)):
        raise ValueError("Inconsistent time or kinetic energy split.")
    scale = float(np.max(np.abs(work)))
    active = np.flatnonzero(np.abs(work) > .01*scale)

    def station(i):
        return {
            "increment": rows[i]["increment"], "time": float(time[i]),
            "kinetic_energy": float(total[i]), "external_work": float(work[i]),
            "added_fraction_of_kinetic": float(added[i]/total[i]) if total[i] else None,
            "kinetic_over_abs_work": (float(total[i]/abs(work[i]))
                                      if abs(work[i]) > .01*scale else None),
        }

    return {
        "stations": len(rows), "stations_above_floor": len(active),
        "work_floor": .01*scale, "journal_tip": journal["sha256_tip"],
        "peak_kinetic": station(int(total.argmax())),
        "peak_ratio": (station(active[np.argmax(total[active]/np.abs(work[active]))])
                       if active.size else None),
        "last_station": station(-1),
        "maximum_balance_error_over_peak_abs_work": (
            float(np.max(abs(values("energy_balance_error")))/scale) if scale else None),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_inertia(args.run), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(f"Cannot audit scaled kinetic energy: {exc}")
