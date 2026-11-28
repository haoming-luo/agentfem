# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare accepted cylinder energy histories using the existing benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
from agentfem import benchmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--radial-cells", type=int, default=8)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for tolerance in (5.e-4, 1.25e-4, 3.125e-5, 7.8125e-6):
        print(f"Starting creep tolerance {tolerance:g}", flush=True)
        try:
            result = benchmarks.creep_thick_cylinder_benchmark(
                radial_cells=args.radial_cells, axial_cells=1, increments=500,
                displacement_degree=6, quadrature_degree=None,
                minimum_increment_hours=5.e-6,
                creep_strain_error_tolerance=tolerance, progress=False)
        except Exception as error:
            args.report.write_text(json.dumps({
                "runs": rows, "acceptable": False, "status": "solve_failed",
                "failed_tolerance": tolerance,
                "error": f"{type(error).__name__}: {error}",
            }, indent=2))
            raise
        rows.append(result.as_dict())
        args.report.write_text(json.dumps({
            "runs": rows, "acceptable": False, "status": "incomplete",
        }, indent=2))
        print(f"Completed creep tolerance {tolerance:g}", flush=True)
    reference = rows[-1]["histories"]
    stations = np.asarray(reference["time_hour"])
    shared = stations >= max(row["histories"]["time_hour"][0] for row in rows)
    stations = stations[shared]
    comparison = {}
    for name in ("elastic_strain_energy_N_mm", "creep_dissipation_N_mm"):
        expected = np.asarray(reference[name])[shared]
        scale = float(np.max(np.abs(expected)))
        errors = []
        for row in rows[:-1]:
            actual = np.interp(stations, row["histories"]["time_hour"], row["histories"][name])
            errors.append(float(np.max(np.abs(actual-expected))/scale))
        comparison[name] = {"max_error_normalized_by_reference_peak": errors}
    passed = all(row["acceptable"] for row in rows) and all(
        value["max_error_normalized_by_reference_peak"][-1] <= .005
        for value in comparison.values())
    record = {"runs": rows, "comparison": comparison,
              "acceptable": passed, "refinement_gate": .005,
              "minimum_increment_hours": 5.e-6,
              "method": "Four full-integration degree-six runs with tolerance reduced fourfold. Linear interpolation within shared accepted times. Final two refinements within0.5% of reference peak, including interpolation error. Self-convergence, not independent transient truth."}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(record, indent=2))
    print(json.dumps(comparison), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
