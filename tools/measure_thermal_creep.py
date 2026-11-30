# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Unprofiled whole-solve timing and separately sampled accepted-path evidence."""

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
from profile_thermal_creep import make_step


def identity():
    from agentfem.constitutive import creep, quadrature
    from agentfem.mechanics import creep as mechanics_creep, _incremental_runtime
    return {name: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
            for name, module in (("creep", creep), ("quadrature", quadrature),
                ("mechanics_creep", mechanics_creep), ("incremental_runtime", _incremental_runtime))}


def accepted_path(cells, increments, output, *, continuous=False):
    step = make_step(cells, increments)
    evidence = {}
    def record(index):
        evidence[f"u_{index}"] = step.solution.x.array.copy()
        evidence[f"temperature_{index}"] = step.temperature.value.x.array.copy()
        evidence[f"stress_{index}"] = step.state.stress.values.copy()
        evidence[f"tangent_{index}"] = step.state.tangent.values.copy()
        evidence[f"creep_{index}"] = step.state.creep_strain.values.copy()
        evidence[f"ceeq_{index}"] = step.state.equivalent_creep_strain.values.copy()
    if continuous:
        original = step._heat_coupling.commit
        def observed_commit(time):
            original(time)
            record(len(step._heat_coupling.history)-1)
        step._heat_coupling.commit = observed_commit
        step.solve()
    else:
        for index, station in enumerate(np.linspace(0., 2., increments+1)[1:]):
            step.solve(until=float(station))
            record(index)
    np.savez_compressed(output.with_suffix(".npz"), **evidence)
    return {
        "accepted_increments": [row.as_dict() for row in step.accepted_increments],
        "heat_history": step._heat_coupling.history,
        "energy_history": [dataclasses.asdict(row) for row in step.energy_history],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=4)
    parser.add_argument("--increments", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--path-only", action="store_true")
    parser.add_argument("--continuous-path", action="store_true",
                        help="Capture accepted frames inside one public solve call.")
    args = parser.parse_args()
    report = {"kernel_sha256": identity(), "cells": args.cells**3,
              "increments": args.increments, "timing_scope": "fresh-state full solve, no profiler",
              "environment": {"python": platform.python_version(),
                  "system": platform.system(), "release": platform.release(),
                  "machine": platform.machine(), "numpy": np.__version__,
                  "threads": {key: os.environ.get(key) for key in
                              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "FI_PROVIDER")},
                  "clock_resolution_seconds": time.get_clock_info("perf_counter").resolution}}
    if args.path_only:
        report["continuous_path"] = args.continuous_path
        report.update(accepted_path(args.cells, args.increments, args.output,
                                   continuous=args.continuous_path))
    else:
        records = []
        for repeat in range(args.repeats+1):
            started = time.perf_counter()
            step = make_step(args.cells, args.increments)
            construction = time.perf_counter()-started
            started = time.perf_counter()
            step.solve()
            elapsed = time.perf_counter()-started
            records.append({"warmup": repeat == 0, "construction_seconds": construction,
                "solve_seconds": elapsed, "accepted": len(step.accepted_increments),
                "attempted": len(step.attempted_increments),
                "outer_iterations": sum(row["outer_iterations"] for row in step._heat_coupling.history),
                "maximum_temperature": float(np.max(step.temperature.value.x.array))})
        report["records"] = records
        report["median_solve_seconds"] = float(np.median([row["solve_seconds"] for row in records[1:]]))
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items()
                     if key not in ("accepted_increments", "heat_history", "energy_history")}))


if __name__ == "__main__":
    main()
