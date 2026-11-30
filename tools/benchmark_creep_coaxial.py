# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Isolated whole-solve A/B measurement, not an installed runtime switch."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import time
from unittest.mock import patch

import agentfem
import numpy as np
from agentfem.constitutive._creep_plasticity import CreepPlasticityMaterial


def assess(paths, output, retain_arrays_in=None):
    records = [json.loads(path.read_text()) for path in paths]
    if [r["mode"] for r in records] != ["tensor", "coaxial", "coaxial", "tensor"]:
        raise ValueError("Provide tensor/coaxial/coaxial/tensor measurements in execution order.")
    maxima = dict(state=0., stress=0., tangent=0., energy=0.)
    gates = dict(state=(1.e-9, 1.e-12), stress=(1.e-9, 2.e-8),
                 tangent=(1.e-8, 1.e-6), energy=(1.e-9, 1.e-10))
    for record in records:
        if hashlib.sha256(Path(record["archive"]).read_bytes()).hexdigest() != record["archive_sha256"]:
            raise ValueError("Measurement archive hash changed.")
        for key in ("fixture", "platform", "python", "threads"):
            assert record[key] == records[0][key], key
        assert all(s["accepted_time"] == 2. and s["accepted_increments"] == 8 for s in record["records"])
    with np.load(records[0]["archive"], allow_pickle=False) as reference:
        for record in records[1:]:
            with np.load(record["archive"], allow_pickle=False) as candidate:
                assert set(candidate.files) == set(reference.files)
                for key in reference.files:
                    a, b = candidate[key], reference[key]
                    if a.dtype.kind not in "fiu":
                        np.testing.assert_array_equal(a, b)
                        continue
                    kind = ("energy" if ":energy:" in key else "tangent" if key.endswith(":tangent")
                            else "stress" if key.endswith(":stress") else "state")
                    if kind != "energy":
                        assert np.isfinite(a).all() and np.isfinite(b).all(), key
                    else:
                        availability = candidate[key.replace(":energy:", ":energy_available:")]
                        np.testing.assert_array_equal(np.isfinite(a), availability)
                        np.testing.assert_array_equal(np.isfinite(b), availability)
                    np.testing.assert_allclose(a, b, rtol=gates[kind][0], atol=gates[kind][1], equal_nan=True, err_msg=key)
                    finite = np.isfinite(a) & np.isfinite(b)
                    if finite.any():
                        maxima[kind] = max(maxima[kind], float(np.max(np.abs(a[finite]-b[finite]))))
    medians = {mode: float(np.median([s["solve_seconds"] for r in records if r["mode"] == mode
                                    for s in r["records"]])) for mode in ("tensor", "coaxial")}
    reduction = 1.-medians["coaxial"]/medians["tensor"]
    if retain_arrays_in is not None:
        retain_arrays_in.mkdir(parents=True, exist_ok=True)
        for record in records:
            source = Path(record["archive"])
            destination = retain_arrays_in / source.name
            if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() != record["archive_sha256"]:
                raise FileExistsError(f"Unrelated evidence already exists: {destination}")
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            record["archive"] = str(destination.resolve())
    report = dict(scope="local whole-path isotropic J2/creep fixture; not composite contact or MPI",
                  assessment_kernel_sha256=hashlib.sha256(Path(inspect.getfile(CreepPlasticityMaterial)).read_bytes()).hexdigest(),
                  source_identity_note="Kernel frozen across the sequence; assessment fingerprint recorded after measurements.",
                  records=records, median_seconds=medians, reduction_percent=100*reduction,
                  minimum_reduction_percent=10., numerical_gates=gates,
                  maximum_absolute_differences=maxima, numerical_passed=True,
                  performance_passed=reduction >= .1)
    output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tensor", "coaxial"))
    parser.add_argument("--assess", nargs=4, type=Path)
    parser.add_argument("--retain-arrays-in", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--cells", type=int, default=4)
    args = parser.parse_args()
    if args.assess:
        return assess(args.assess, args.output, args.retain_arrays_in)
    if args.mode is None:
        parser.error("--mode is required for a measurement")
    if args.samples < 1 or args.cells < 1:
        parser.error("samples and cells must be positive")
    root = Path(__file__).resolve().parents[1]
    make = runpy.run_path(str(root / "tests/test_creep_prescribed_trial.py"))["make_step"]
    selected = (CreepPlasticityMaterial._update_tensor if args.mode == "tensor"
                else CreepPlasticityMaterial._update_coaxial)
    arrays, records = {}, []
    with patch.object(CreepPlasticityMaterial, "_update_coaxial", selected):
        started = time.perf_counter()
        make("joint", cells=(args.cells,)*3).solve()
        warmup = time.perf_counter()-started
        for index in range(args.samples):
            step = make("joint", cells=(args.cells,)*3)
            started = time.perf_counter()
            step.solve()
            elapsed = time.perf_counter()-started
            values = dict(step.state.snapshot(), displacement=step.solution.x.array,
                          stress=step.state.stress.values, tangent=step.state.tangent.values)
            for name, value in values.items():
                arrays[f"{index}:{name}"] = np.asarray(value).copy()
            for name in step.energy_history[0].as_dict():
                values = [f.as_dict()[name] for f in step.energy_history]
                # Optional channels (e.g. no natural load) are not object/pickle
                # arrays. Retain availability separately from numerical values.
                arrays[f"{index}:energy_available:{name}"] = np.asarray([v is not None for v in values])
                arrays[f"{index}:energy:{name}"] = np.asarray([np.nan if v is None else v for v in values], dtype=float)
            records.append(dict(solve_seconds=elapsed, accepted_time=step.accepted_time,
                                accepted_increments=len(step.accepted_increments)))
    archive = args.output.with_suffix(".npz")
    np.savez(archive, **arrays)
    payload = dict(mode=args.mode, source=agentfem.__file__, fixture=f"{args.cells**3} Hex8; load/hold/reverse/hold; eight increments",
                   kernel_sha256=hashlib.sha256(Path(inspect.getfile(CreepPlasticityMaterial)).read_bytes()).hexdigest(),
                   platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                   threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                   warmup_seconds=warmup, records=records, archive=str(archive),
                   archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   median_seconds=float(np.median([r["solve_seconds"] for r in records])))
    args.output.write_text(json.dumps(payload, indent=2)+"\n")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
