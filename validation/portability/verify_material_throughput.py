# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""FP64 J2 material batches. Separate host-to-host updates from resident arithmetic."""
import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import tracemalloc

_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":
    # Set these before importing NumPy, FE libraries or optional PyTorch.
    os.environ.update(dict.fromkeys(_THREADS, "1"))

import numpy as np

from agentfem.constitutive import _j2_batch as batch, plasticity as c
from agentfem.constitutive._device_batch import DeviceBatch


def _inputs(law, n):
    x = np.random.default_rng(17).standard_normal((n, 3, 3))
    x = .002 * (x + x.swapaxes(1, 2))
    x[::7] = 0.
    x[1::29] = .001 * np.eye(3)
    pe, p = batch.integrate(law, -.6 * x, np.zeros_like(x), np.zeros(n),
                            device="cpu", factored=True)[2:4]
    return (x, pe, p), (-.8 * x, pe, p)


def _verify(law, inputs, result, dense):
    # Compare all 81 tangent entries, including both shear permutations.
    # Tiled expansion bounds verification storage for large factored runs.
    n = len(inputs[0])
    for i in range(0, n, 2048):
        part = slice(i, i + 2048)
        for j, (actual, expected) in enumerate(zip(result, dense, strict=True)):
            a = actual[part]
            if j == 1 and a.ndim == 2:
                a = batch.expand_tangent(a, law.bulk_modulus)
            if a.dtype != np.float64 or not np.isfinite(a).all():
                raise AssertionError("Expected finite FP64 outputs.")
            np.testing.assert_allclose(a, expected[part], rtol=1.e-10,
                                       atol=1.e-9 if j == 1 else 1.e-12)
    x, pe, p = inputs
    for i in np.unique(np.linspace(0, n - 1, 17, dtype=int)):
        ref = law.update(x[i], c.J2PlasticState(pe[i], p[i]))
        expected = (ref.stress, ref.algorithmic_tangent, ref.state.plastic_strain,
                    ref.state.equivalent_plastic_strain, ref.plastic_multiplier_increment)
        for j, (a, exact) in enumerate(zip(dense, expected, strict=True)):
            np.testing.assert_allclose(a[i], exact, rtol=1.e-10, atol=1.e-9 if j == 1 else 1.e-12)


def _resident(torch, device, law, inputs):
    """Time like-for-like point arithmetic with all inputs already local."""
    xp = np if torch is None else torch

    def send(a):
        return a if torch is None else torch.as_tensor(a, device=device)

    basis = tuple(map(send, batch._device_constants(law)))
    strains = tuple(send(trial[0]) for trial in inputs)
    accepted = tuple(map(send, inputs[0][1:]))
    z = xp.empty((len(strains[0]), 8), dtype=xp.float64,
                 **({} if torch is None else {"device": device}))

    def update(index):
        return batch._radial_return(xp, basis[:4], law, strains[index], *accepted,
                                    table=basis[4:] or None, factored=True, tangent_out=z)
    return update


def _measure(law, inputs, references, repeats, *, torch=None, factored=True, resident=False):
    n = len(inputs[0][0])
    workspace = DeviceBatch() if torch is not None and factored and not resident else None
    device = None
    if torch is not None:
        torch.cuda.synchronize()
        device = torch.device("cuda", torch.cuda.current_device())
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    if resident:
        update = _resident(torch, device, law, inputs)
    else:
        def update(index):
            return batch.integrate(law, *inputs[index], device="cuda" if torch else "cpu",
                                   factored=factored, workspace=workspace)

    elapsed = []
    for run in range(repeats + 1):
        index = run % 2
        if torch is not None:
            torch.cuda.synchronize()
        started = perf_counter()
        result = update(index)
        if torch is not None:
            torch.cuda.synchronize()
        elapsed.append((perf_counter() - started) * 1000.)
        if resident and torch is not None:
            if any(field.device != device for field in result):
                raise AssertionError("A resident trial left the requested device.")
            result = tuple(field.cpu().numpy() for field in result)
        _verify(law, inputs[index], result, references[index])
        del result
    warm = median(elapsed[1:])
    report = dict(first_ms=elapsed[0], samples_ms=elapsed[1:], median_ms=warm,
                  points_per_second=n * 1000 / warm)
    if torch is not None:
        report["peak_torch_bytes_above_baseline"] = torch.cuda.max_memory_allocated() - baseline
        if workspace:
            stats = workspace.stats
            if (stats["allocations"] != 1 or stats["history_hits"] != (repeats if workspace.resident else 0)
                    or stats["output_bytes"] != 28 * 8 * n * (repeats + 1)):
                raise AssertionError("Unexpected workspace lifetime, history reuse or payload.")
            report.update(transfers=dict(stats), resident_history=workspace.resident)
    # A separate replay measures allocator visibility without timing tracemalloc.
    if not resident:
        tracemalloc.start()
        try:
            output = update(0)
            report["peak_traced_host_bytes"] = tracemalloc.get_traced_memory()[1]
            del output
        finally:
            tracemalloc.stop()
    return report


def run(device, sizes, repeats):
    if device not in ("cpu", "cuda") or not sizes or min(*sizes, repeats) < 1:
        raise ValueError("Use cpu or cuda, positive point counts and at least one repetition.")
    hardware = dict(device=device, python=platform.python_version(), platform=platform.platform(),
                    numpy=np.__version__, threads={key: os.getenv(key) for key in _THREADS})
    torch = None
    if device == "cuda":
        from mpi4py import MPI
        torch = batch._cuda()
        if MPI.COMM_WORLD.size != 1 or torch.cuda.device_count() != 1:
            raise RuntimeError("Use one rank and one visible NVIDIA device.")
        hardware.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                        cuda=torch.version.cuda)
    curve = c.TabulatedIsotropicHardening(
        (0., .0001, .0005, .001, .002, .003, .006), (200., 204., 209., 216., 220., 222., 232.))
    laws = {"linear": c.J2LinearIsotropicHardening(200000., .3, 200., 2000.),
            "tabulated": c.J2TabulatedIsotropicHardening(200000., .3, curve)}
    cases = []
    for size in sizes:
        for name, law in laws.items():
            inputs = _inputs(law, size)
            refs = tuple(batch.integrate(law, *trial, device="cpu") for trial in inputs)
            args = (law, inputs, refs, repeats)
            row = dict(points=size, hardening=name, scalar_points=min(17, size))
            for mode in ("dense", "factored"):
                row["cpu_" + mode] = _measure(*args, factored=mode == "factored")
                if torch is not None:
                    row["cuda_" + mode] = _measure(*args, torch=torch, factored=mode == "factored")
            row["cpu_resident_kernel"] = _measure(*args, resident=True)
            if torch is not None:
                row["cuda_resident_kernel"] = _measure(*args, torch=torch, resident=True)
            cases.append(row)
            del args, refs
    return dict(environment=hardware, cases=cases, precision="float64", repeats=repeats,
                scope="Alternating strain trials with the same accepted history. Dense and factored "
                      "include validation, transfers and host outputs. Resident kernel excludes staging, "
                      "host checks and publication on both devices. Full tangent and scalar controls run outside timing. "
                      "Transfer counters include the first call. Host peaks are traced in a separate replay. "
                      "Torch peaks include device inputs and workspace, excluding driver allocations.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--points", type=int, nargs="+", default=[96, 2048, 32769, 131073])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    result = run(args.device, args.points, args.repeats)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
