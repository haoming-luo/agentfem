# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect scaled kinetic energy at accepted stations; never infer an unscaled solution."""
import argparse
import json
from pathlib import Path

from agentfem.results import read_accepted_history
from agentfem.results._inertia import scaled_energy_history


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

    return {**scaled_energy_history(rows), "journal_tip": journal["sha256_tip"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_inertia(args.run), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(f"Cannot audit scaled kinetic energy: {exc}")
