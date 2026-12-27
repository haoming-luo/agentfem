# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed longitudinal eigenmode control with identical output schedules."""

import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, state, studies, time


def axial_mode(n, steps, policy, *, transverse=1, output=None):
    """Fixed-free longitudinal mode. E=rho=1, nu=0, unit length and wave speed."""
    if policy is not None and policy.device == "auto":
        from dataclasses import replace
        policy = replace(policy, device="cpu")
    extra = {}
    if policy is not None and policy.device == "cuda":
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        extra["available_bytes"] = int(torch.cuda.mem_get_info()[0]) + torch.cuda.memory_reserved()
    start = perf_counter()
    cells = (n, transverse, transverse)
    d = mesh.cuboid((0.,)*3, (1.,)*3, cells, comm=MPI.COMM_SELF, cell_type="hexahedron")
    model = models.create(mesh=d, study=studies.dynamic_solid(dimension=3, method="explicit"))
    u = model.field(fields.displacement(d, degree=1))
    model.material(constitutive.isotropic_elastic(young=1., poisson=0., density=1.))
    model.fix(u, on=mesh.face(d, axis="x", value=0., tag=1))
    initial = state.second_order_state(u)
    x = initial.v.function_space.tabulate_dof_coordinates()[:, 0]
    shape = np.sin(np.pi * x / 2.)
    speed = 1.e-4
    initial.v.x.array[::3] = speed * shape
    dt = 1. / steps
    options = {} if policy is None else dict(execution_kernel=policy)
    step = model.step(target=u, state=initial, dt=dt, steps=steps, progress=False,
                      save_every=steps//2, **options)
    bound = perf_counter()
    result = step.solve_result(output=output)
    if policy is not None and policy.device == "cuda":
        torch.cuda.synchronize()
        extra["peak_bytes"] = torch.cuda.max_memory_reserved()
    end = perf_counter()
    moved = step.state.u.x.array.reshape(-1, 3)
    # Lumped Q1 dispersion and central differences both have closed forms.
    frequency = 2. * n * np.sin(np.pi / (4. * n))
    phase = 2. * np.arcsin(.5 * frequency * dt)
    discrete = speed * dt * np.sin(steps * phase) / np.sin(phase)
    np.testing.assert_allclose(moved[:, 0], discrete * shape, rtol=2.e-12, atol=1.e-16)
    np.testing.assert_allclose(moved[:, 1:], 0., atol=1.e-16)
    amplitude = float(np.max(moved[:, 0]) / speed)
    if policy is not None:
        executed = result.metadata["resident_execution"]
        extra.update(execution=executed)
        if executed["executed_device"] != policy.device or executed["completed"] != steps:
            raise RuntimeError("Execution differs from the request.")
        if policy.capture and not executed["measurements"]["graph_windows"]:
            raise RuntimeError("No graph was replayed.")
    return dict(**extra, wall_ms=1000*(end-start), setup_ms=1000*(bound-start),
                continuum_error=abs(amplitude - 2. / np.pi),
                temporal_error=abs(amplitude - np.sin(frequency) / frequency),
                discrete_error=float(np.max(abs(moved[:, 0]-discrete*shape))))


def qualify(device, divisions=(8, 32), repeats=3):
    if __package__:
        from .verify_resident_project import _compare_frames
    else:
        from verify_resident_project import _compare_frames

    modes = dict(ordinary=None, resident=time.ResidentExecution())
    if device == "cuda":
        modes["eager"] = time.ResidentExecution(device=device)
        modes["cuda"] = time.ResidentExecution(device=device, capture=True)
    elif device != "cpu":
        raise ValueError("Expected cpu or cuda")
    if repeats < 1 or MPI.COMM_WORLD.size != 1:
        raise ValueError("Use at least one repeat on one rank.")
    rows = []
    with TemporaryDirectory() as folder:
        for n in divisions:
            results = {key: [] for key in modes}
            for i in range(repeats + 1):
                for name in (reversed(modes) if i % 2 else modes):
                    path = Path(folder) / f"wave-{n}-{i}-{name}.xdmf"
                    record = axial_mode(n, 128, modes[name], transverse=n//2, output=path)
                    record["frame_errors"] = _compare_frames(
                        path.with_suffix(".h5"), Path(folder)/f"wave-{n}-0-ordinary.h5")
                    record["verified"] = True
                    results[name].append(record)
            medians = {k: median(r["wall_ms"] for r in v[1:]) for k, v in results.items()}
            row = dict(cells=n*(n//2)**2, median_ms=medians, runs=results,
                       first_ms={k: v[0]["wall_ms"] for k, v in results.items()})
            if device == "cuda":
                # Each comparison includes setup and three frames. Keep the
                # ordinary solver as an independent end-to-end control.
                for name, key in (("cuda", "advice"), ("eager", "eager_advice")):
                    reports = [dict(ready=True, execution=results[k][0]["execution"])
                               for k in ("resident", name)]
                    advice = time.recommend_resident(
                        *reports, measurements=results["resident"][1:] + results[name][1:],
                        free_bytes=min(r["available_bytes"] for r in results[name]))
                    advice["faster_than_ordinary"] = (
                        max(r["wall_ms"] for r in results[name][1:]) <
                        min(r["wall_ms"] for r in results["ordinary"][1:]))
                    row[key] = advice
            rows.append(row)
    return dict(device=device, increments=128, save_every=64, rows=rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(qualify(args.device), stream, indent=2, allow_nan=False)
