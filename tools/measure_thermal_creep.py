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
import dolfinx
from mpi4py import MPI
from petsc4py import PETSc
from profile_thermal_creep import make_step


def identity():
    from agentfem.constitutive import creep, quadrature
    from agentfem.mechanics import creep as mechanics_creep, _incremental_runtime, _creep_heat
    from agentfem.time import _staggered
    return {name: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
            for name, module in (("creep", creep), ("quadrature", quadrature),
                ("mechanics_creep", mechanics_creep), ("incremental_runtime", _incremental_runtime),
                ("creep_heat", _creep_heat), ("staggered", _staggered))}


def accepted_path(cells, increments, output, *, continuous=False, factor_solver=None):
    step = make_step(cells, increments, factor_solver=factor_solver)
    evidence = {}
    backend_records = []
    def record(index):
        evidence[f"u_{index}"] = step.solution.x.array.copy()
        evidence[f"temperature_{index}"] = step.temperature.value.x.array.copy()
        evidence[f"stress_{index}"] = step.state.stress.values.copy()
        evidence[f"tangent_{index}"] = step.state.tangent.values.copy()
        evidence[f"creep_{index}"] = step.state.creep_strain.values.copy()
        evidence[f"ceeq_{index}"] = step.state.equivalent_creep_strain.values.copy()
        # Inspect only during separately recorded paths, never timed solves.
        # Old baselines may destroy their mechanical KSP before this boundary.
        mechanical = getattr(step, "_mechanical_ksp", None)
        thermal = getattr(step._heat_coupling, "_solver", None)
        backend_records.append({
            "accepted_index": index,
            "mechanical_factor_solver": (None if mechanical is None
                                         else mechanical.getPC().getFactorSolverType()),
            "thermal_factor_solver": (None if thermal is None
                                      else thermal.ksp.getPC().getFactorSolverType()),
        })
    observed_started = time.perf_counter()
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
    observed_seconds = time.perf_counter()-observed_started
    phase = {"scope": "accepted-path observation, not an unprofiled timing replicate",
             "phase": "writing_arrays", "solve_and_snapshot_seconds": observed_seconds,
             "accepted": len(step.accepted_increments)}
    output.with_suffix(".path-status.json").write_text(json.dumps(phase, indent=2)+"\n")
    write_started = time.perf_counter()
    np.savez_compressed(output.with_suffix(".npz"), **evidence)
    phase.update(phase="arrays_written", array_write_seconds=time.perf_counter()-write_started)
    output.with_suffix(".path-status.json").write_text(json.dumps(phase, indent=2)+"\n")
    return {
        "accepted_increments": [row.as_dict() for row in step.accepted_increments],
        "heat_history": step._heat_coupling.history,
        "energy_history": [dataclasses.asdict(row) for row in step.energy_history],
        "observed_factor_solvers": backend_records,
        "path_observation_timing": phase,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cells", type=int, default=4)
    parser.add_argument("--increments", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--factor-solver", help="Explicit direct backend; omitted preserves PETSc selection.")
    parser.add_argument("--path-only", action="store_true")
    parser.add_argument("--continuous-path", action="store_true",
                        help="Capture accepted frames inside one public solve call.")
    args = parser.parse_args()
    if args.cells < 1 or args.increments < 1 or args.repeats < 0:
        parser.error("Cells and increments must be positive; repeats must be nonnegative.")
    report = {"kernel_sha256": identity(), "cells": args.cells**3,
              "fixture_sha256": hashlib.sha256(Path(inspect.getfile(make_step)).read_bytes()).hexdigest(),
              "requested_factor_solver": args.factor_solver,
              "increments": args.increments, "timing_scope": "fresh-state full solve, no profiler",
              "environment": {"python": platform.python_version(),
                  "system": platform.system(), "release": platform.release(),
                  "machine": platform.machine(), "numpy": np.__version__,
                  "dolfinx": dolfinx.__version__, "petsc": PETSc.Sys.getVersion(),
                  "mpi_library": MPI.Get_library_version().strip(),
                  "threads": {key: os.environ.get(key) for key in
                              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "FI_PROVIDER")},
                  "clock_resolution_seconds": time.get_clock_info("perf_counter").resolution}}
    if args.path_only:
        report["continuous_path"] = args.continuous_path
        report.update(accepted_path(args.cells, args.increments, args.output,
                                   continuous=args.continuous_path, factor_solver=args.factor_solver))
    else:
        records = []
        for repeat in range(args.repeats+1):
            started = time.perf_counter()
            step = make_step(args.cells, args.increments, factor_solver=args.factor_solver)
            construction = time.perf_counter()-started
            started = time.perf_counter()
            step.solve()
            elapsed = time.perf_counter()-started
            records.append({"warmup": repeat == 0, "construction_seconds": construction,
                "solve_seconds": elapsed, "accepted": len(step.accepted_increments),
                "attempted": len(step.attempted_increments),
                "outer_iterations": sum(row["outer_iterations"] for row in step._heat_coupling.history),
                "maximum_temperature": float(np.max(step.temperature.value.x.array))})
            # Retain completed repetitions if a later one reaches the external
            # resource budget. These writes are outside the timed solve.
            args.output.with_suffix(".partial.json").write_text(json.dumps(
                {**report, "complete": False, "records": records}, indent=2)+"\n", encoding="utf-8")
            print(f"Completed {'warm-up' if repeat == 0 else f'repetition {repeat}'}: {elapsed:.6f}s", flush=True)
        report["records"] = records
        report["complete"] = True
        report["median_solve_seconds"] = (
            float(np.median([row["solve_seconds"] for row in records[1:]]))
            if args.repeats else None
        )
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items()
                     if key not in ("accepted_increments", "heat_history", "energy_history")}))


if __name__ == "__main__":
    main()
