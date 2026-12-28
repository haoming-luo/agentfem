# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure complete implicit paths and explicit wave runs at matched mesh sizes."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from agentfem import solvers, time
from agentfem.backends import _cudss
import history_verification as histories
import j2
import nonlinear_verification as reference
from verify_gpu import check_solid, hardware, solid
from verify_gpu_operators import _check_sparse
from verify_resident_project import _compare_frames
from verify_resident_wave import axial_mode


def trajectory(name, sparse):
    """Compare a single solver lifetime with eight separate CPU solves."""
    import creep
    import maxwell

    law, mode = name.split("-")
    if law == "creep":
        fixture = patch.object(creep, "THERMAL", mode)
        factory = creep.specimen
    else:
        fixture = patch.object(maxwell, "TEMPERATURE", 400.0 if mode == "cold" else 420.0)
        factory = maxwell.specimen
    with fixture:
        ref = histories.history(factory, name, retry=False)
        step = factory()
    if sparse:
        step.solver_options = replace(
            step.solver_options, linear_solver=solvers.direct_solver(package=_cudss.PACKAGE)
        )
    with _cudss.measure() as stats:
        result = histories.history(lambda: step, name, retry=False, continuous=True)
    histories.validate(ref, name)
    histories.validate(result, name)
    _check_sparse(stats, sparse)
    if sparse:
        assert step.summary()["equilibrium"]["algebra"] == _cudss.ALGEBRA
        assert stats["plans"] == 1 + int(name in histories.COUPLED)
        if law == "maxwell":
            assert stats["factorizations"] == 1 and stats["numeric_reuses"] > 0
    return dict(
        increments=len(step.accepted_increments),
        sparse=stats,
        max_abs=histories.compare_fields(ref, result),
    )


def cycle(scale, mode):
    """Time model creation through final history extraction, excluding comparisons."""
    sparse = mode in ("solve_only", "combined")
    device = "cuda" if mode == "combined" else "cpu"
    frames = []

    def observe(event):
        if event.kind == "increment_converged":
            s, e = step.state, step.energy_history[-1]
            frames.append(
                dict(
                    U=step.solution.x.array.reshape(-1, 3).copy(),
                    RF=step.reaction_field().x.array.reshape(-1, 3).copy(),
                    S=s.stress.values.copy(),
                    PE=s.plastic_strain.values.copy(),
                    PEEQ=s.equivalent_plastic_strain.values.ravel().copy(),
                    energy=np.array(
                        [
                            e.elastic_strain_energy,
                            e.isotropic_hardening_energy,
                            e.plastic_dissipation,
                            e.internal_energy,
                        ]
                    ),
                )
            )

    with patch.dict(os.environ, AGENTFEM_J2_DEVICE=device), _cudss.measure() as stats:
        start = perf_counter()
        step = j2.specimen(divisions=(3 * scale, 2 * scale, 2 * scale))
        # Refined grids amplify the transverse near-zero stress residual.
        # Use the same tighter Newton tolerance for MUMPS and cuDSS.
        step.solver_options = replace(
            step.solver_options,
            relative_tolerance=1.0e-13,
            linear_solver=solvers.direct_solver(package=_cudss.PACKAGE if sparse else "mumps"),
        )
        step.progress = observe
        step.solve()
        elapsed = 1000 * (perf_counter() - start)
    assert len(frames) == len(step.attempted_increments) == 8
    values = {key: np.stack([row[key] for row in frames]) for key in frames[0]}
    values["nodes"] = step.solution.function_space.tabulate_dof_coordinates().copy()
    values["points"] = step.state.stress.owned_physical_points.reshape(-1, 3)
    reference.validate(values, refinement=scale)
    iterations = [i.iterations for i in step.accepted_increments]
    _check_sparse(stats, sparse)
    if sparse:
        assert stats["factorizations"] + stats["numeric_reuses"] == sum(iterations)
        assert stats["solves"] - stats["refinements"] == sum(iterations)
        assert stats["plans"] == 1
    backend = step.summary()["equilibrium"]["algebra"]
    assert (backend == _cudss.ALGEBRA) == sparse
    info = step.state.summary()
    assert info["integration_device"] == device
    free = np.ones(values["U"][0].size, dtype=bool)
    for bc in step.bcs:
        free[bc.dof_indices()[0]] = False
    row = dict(
        wall_ms=elapsed,
        free_dofs=int(free.sum()),
        algebra=backend,
        material=device,
        iterations=iterations,
    )
    if sparse:
        row["sparse"] = stats
    if device == "cuda":
        row["transfers"] = info["device_transfers"]
    return row, values


def comparisons(samples, cpu):
    """Exclude the first run and pair times by round, never across machines."""
    if len(samples) != len(cpu) or len(cpu) < 2:
        raise ValueError("Need a warm-up and paired observations.")
    a, b = (np.array([p["wall_ms"] for p in rows[1:]]) for rows in (samples, cpu))
    if not all(np.all(np.isfinite(x) & (x > 0.0)) for x in (a, b)):
        raise ValueError("Invalid elapsed time.")
    ratios = b / a
    return dict(
        median_ms=median(a),
        paired_ratio=median(ratios),
        wins=int(np.sum(b > a)),
        minimum_ratio=float(ratios.min()),
        maximum_ratio=float(ratios.max()),
    )


def series(modes, repeats, run, compare):
    samples = {mode: [] for mode in modes}
    control = None
    for i in range(repeats + 1):
        for name in reversed(modes) if i % 2 else modes:
            row, values = run(name, i)
            if control is None:
                control = values
            row["max_abs"] = compare(values, control)
            samples[name].append(row)
    timing = {name: comparisons(rows, samples["cpu"]) for name, rows in samples.items()}
    return dict(timing=timing, runs=samples)


def compare_cycle(values, expected):
    fields = dict(U="U", RF="force", S="S", PE="E", PEEQ="E", energy="energy")
    for key in ("nodes", "points"):
        np.testing.assert_array_equal(values[key], expected[key])
    return {
        k: max(reference.difference(q, a, b) for a, b in zip(values[k], expected[k], strict=True))
        for k, q in fields.items()
    }


def linear(n, name):
    start = perf_counter()
    fields = solid(n, None if name == "cpu" else _cudss.PACKAGE)
    elapsed = 1000 * (perf_counter() - start)
    return dict(wall_ms=elapsed, **fields[-1]), fields


def compare_linear(values, expected):
    check_solid(values, expected)
    return dict(U=float(np.max(np.abs(values[0] - expected[0]))))


def qualify(device, repeats, scales, waves, cubes=()):
    if repeats < 1 or any(n < 1 for n in (*scales, *cubes)) or any(n < 2 for n in waves):
        raise ValueError("Expected positive mesh scales and repeats, wave divisions >= 2.")
    data = hardware(device)
    data.pop("module")
    modes = ["cpu"]
    policies = dict(cpu=time.ResidentExecution(device="cpu"))
    if device == "cuda":
        modes.extend(("solve_only", "combined"))
        policies["graph"] = time.ResidentExecution(device="cuda", capture=True)
    report = dict(environment=data, repeats=repeats, implicit=[], wave=[], linear=[])
    if scales:
        report["histories"] = {k: trajectory(k, device == "cuda") for k in histories.PROJECTS}
    for n in cubes:
        row = series(modes[:2], repeats, lambda name, _, n=n: linear(n, name), compare_linear)
        report["linear"].append(dict(cells=n**3, dofs=3 * (n + 1) ** 3, **row))
    for n in waves:
        with TemporaryDirectory() as folder:

            def wave(name, i, n=n):
                path = Path(folder) / f"{i}-{name}.xdmf"
                result = axial_mode(n, 128, policies[name], transverse=n // 2, output=path)
                execution = result["execution"]
                assert execution["executed_device"] == ("cpu" if name == "cpu" else "cuda")
                assert execution["completed"] == 128 and execution["elements"] == n * (n // 2) ** 2
                assert bool(execution["measurements"]["graph_windows"]) == (name == "graph")
                return dict(
                    wall_ms=result["wall_ms"],
                    discrete_error=result["discrete_error"],
                    device=result["execution"]["executed_device"],
                    graphs=result["execution"]["measurements"]["graph_windows"],
                ), path.with_suffix(".h5")

            row = series(list(policies), repeats, wave, _compare_frames)
            report["wave"].append(dict(cells=n * (n // 2) ** 2, **row))
    for scale in scales:
        # Record every Newton count. A load exactly at yield may take one
        # extra correction on a refined mesh even with matching histories.
        row = series(
            modes,
            repeats,
            lambda name, _, scale=scale: cycle(scale, name),
            compare_cycle,
        )
        report["implicit"].append(dict(cells=12 * scale**3, **row))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--scales", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--waves", type=int, nargs="*", default=[8, 12, 16, 20, 24, 32])
    p.add_argument("--cubes", type=int, nargs="*", default=[6, 8, 10, 12, 14, 16])
    p.add_argument("--only", choices=["wave", "implicit", "linear"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    values = qualify(
        args.device,
        args.repeats,
        args.scales if args.only in (None, "implicit") else (),
        args.waves if args.only in (None, "wave") else (),
        args.cubes if args.only in (None, "linear") else (),
    )
    args.output.write_text(json.dumps(values, allow_nan=False, indent=2))
