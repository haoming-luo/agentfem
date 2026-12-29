# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local paired measurements. Calibration is explicit and never runs at install."""

from contextvars import ContextVar
from hashlib import sha256
from importlib import metadata
import json
import math
import os
import platform
from statistics import median
from time import perf_counter, time

from . import __version__
from ._execution_environment import execution_environment

_measuring = ContextVar("compute_calibration", default=False)
_SCHEMA = "agentfem.compute.v1"


def _root():
    from .community import state_path
    return state_path().parent / "compute"


def has_local_profiles():
    try:
        return _root().is_dir()
    except (OSError, RuntimeError):
        return False


def _accelerator():
    """Use the active CUDA runtime, including its device masking. Never enumerate by physical ID."""
    try:
        from cuda.bindings import runtime as rt

        def checked(reply):
            if int(reply[0]):
                raise RuntimeError("CUDA query failed")
            return reply[1:]

        index, = checked(rt.cudaGetDevice())
        props, = checked(rt.cudaGetDeviceProperties(index))
        free, total = checked(rt.cudaMemGetInfo())
        driver, = checked(rt.cudaDriverGetVersion())
        return dict(status="visible", device=int(index), name=bytes(props.name).split(b"\0")[0].decode(),
                    driver_api=int(driver), total_bytes=int(total), free_bytes=int(free))
    except Exception:
        # Explicit dynamics can run with a PyTorch wheel alone.
        try:
            from .dependencies import cuda_torch
            cuda = cuda_torch("compute inventory").cuda
            index = cuda.current_device()
            free, total = cuda.mem_get_info(index)
            return dict(status="visible", device=index, name=cuda.get_device_name(index),
                        total_bytes=total, free_bytes=free)
        except Exception:
            return dict(status="unavailable")


def hardware(*, probe_gpu=False):
    from ._resource_budget import cpu_quota, memory_limits
    env = execution_environment(project=".", output=".")
    caps = memory_limits()
    limits = [c["limit_bytes"] for c in caps["cgroups"]]
    return dict(default="auto", platform=platform.system(), architecture=platform.machine(),
                under_wsl=env["under_wsl"], visible_cpus=env["visible_cpus"], cpu_quota=cpu_quota(),
                memory_bytes=env["memory_bytes"], cgroup_limit_bytes=min(limits, default=None),
                threads=env["thread_environment"],
                gpu=_accelerator() if probe_gpu else dict(status="not_probed"))


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _machine(info):
    # Exclude transient pressure, device serials, user paths and host names.
    packages = {}
    for package in ("numpy", "scipy", "fenics-dolfinx", "petsc4py", "nvmath-python",
                    "cuda-bindings", "torch", "nvidia-cudss-cu12", "nvidia-cudss-cu13"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    gpu = {k: v for k, v in info["gpu"].items() if k != "free_bytes"}
    config = {k: v for k, v in info.items() if k not in ("gpu", "memory_bytes")}
    return _digest([_SCHEMA, __version__, platform.python_version(), platform.release(),
                    platform.processor(), config, packages, gpu, info["memory_bytes"].get("MemTotal"),
                    os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("CUDA_LAUNCH_BLOCKING"),
                    os.getenv("AGENTFEM_J2_DEVICE")])


def workload(model, request, provider):
    """Hash the physical layout and declared cost controls, never the chosen device."""
    from dataclasses import replace
    from .mechanics._resident_inputs import mesh_identity
    from .step_providers import _policy_value_summary, _target_summary
    from .time._resident_state import fingerprint
    target = request.target
    primary = getattr(target, "value", target)
    space = primary.function_space
    state = request.option("state")
    initial = [primary.x.array]
    for name in ("v", "a"):
        field = getattr(state, name, None)
        if hasattr(field, "x"):
            initial.append(field.x.array)
    options = {k: _policy_value_summary(v) for k, v in request.options.items()
               if k not in ("name", "solver_options") and v is not None}
    # Registered Step objects contain execution history, including the chosen backend.
    description = replace(model, steps=[]).summary()
    return _digest([provider.name, _target_summary(target), mesh_identity(space), fingerprint(*initial),
                    description, options, _policy_value_summary(request.procedure)])


def _stable_gain(cpu, gpu):
    """Require separation even at the least favorable observed times."""
    return max(gpu) * 1.05 < min(cpu)


def _winner(cpu, gpu):
    if not isinstance(cpu, list) or not isinstance(gpu, list) or not 3 <= len(cpu) == len(gpu) <= 20 or not all(
            type(x) in (int, float) and math.isfinite(x) and x > 0 for x in cpu + gpu):
        raise ValueError("Expected 3 to 20 finite paired timings.")
    return "gpu" if _stable_gain(cpu, gpu) else "cpu"


def select(model, request, provider):
    """Use only verified local evidence. In particular, a cold CPU path never imports CUDA."""
    if _measuring.get():
        return {"workload": workload(model, request, provider)}
    try:
        root = _root()
        key = workload(model, request, provider)
        path = root / (key + ".json")
        if not path.is_file():
            return dict(reason="uncalibrated", workload=key)
        with path.open("rb") as stream:
            data = stream.read(8193)
            if len(data) > 8192:
                return dict(reason="invalid_calibration")
            row = json.loads(data)
        if (row["schema"] != _SCHEMA or row["workload"] != key or row["verified"] is not True
                or type(row["created"]) not in (int, float)
                or not 0 <= time() - row["created"] <= 30 * 86400):
            return dict(reason="stale_calibration")
        cpu, gpu = row["cpu_ms"], row["gpu_ms"]
        winner = _winner(cpu, gpu)
        report = dict(workload=key, pairs=len(cpu), cpu_ms=median(cpu), gpu_ms=median(gpu))
        if winner == "cpu":
            return dict(report, reason="no_stable_gain")
        info = hardware(probe_gpu=True)
        if info["gpu"]["status"] != "visible" or row["machine"] != _machine(info):
            return dict(reason="hardware_changed")
        if type(row["free_bytes"]) is not int or not 0 < row["free_bytes"] <= info["gpu"]["free_bytes"]:
            return dict(report, reason="less_free_memory")
        return dict(report, reason="verified_local_gain")
    except Exception:
        # A measurement is an optional cache, never an input to the equations.
        return dict(reason="invalid_calibration")


def calibrate(build, *, observe, repeats):
    """Only explicit paired solves can write a local performance record."""
    import gc

    import numpy as np
    from mpi4py import MPI
    from ._atomic_text import atomic_write_text
    from .backends import _cudss

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Calibrate on one rank.")
    if type(repeats) is not int or not 3 <= repeats <= 20:
        raise ValueError("Use 3 to 20 measured pairs.")
    if not callable(observe) or not callable(build):
        raise TypeError("Provide a fresh Step factory and a numerical observer.")
    info = hardware(probe_gpu=True)
    if info["gpu"]["status"] != "visible":
        raise RuntimeError("AFM-COMPUTE: no visible CUDA device for calibration.")
    machine = _machine(info)
    timings = {"cpu": [], "gpu": []}
    key = reference = None
    free = info["gpu"]["free_bytes"]
    for i in range(repeats + 1):
        for device in (("gpu", "cpu") if i % 2 else ("cpu", "gpu")):
            if device == "gpu":
                free = min(free, _accelerator()["free_bytes"])
            token = _measuring.set(True)
            try:
                start = perf_counter()
                step = build(device)
            finally:
                _measuring.reset(token)
            record = step.execution_context.compute
            if record["requested"] != device or record["selected"] != device or "workload" not in record:
                raise ValueError("The factory must pass compute=device to a fresh Step.")
            key = key or record["workload"]
            if key != record["workload"]:
                raise ValueError("The calibration workload changed.")
            with _cudss.measure() as stats:
                result = step.solve_result()
            elapsed = (perf_counter() - start) * 1000
            if result.status != "completed":
                raise ValueError("Calibration requires completed results.")
            if result.verification is not None:
                result.verification.require(result.verification.minimum_trust_level or "converged")
            resident = result.metadata.get("resident_execution", {})
            if resident:
                actual = resident["executed_device"] == "cuda"
                if resident["completed"] != step.steps:
                    raise ValueError("Incomplete explicit run.")
                if actual and resident["requested"]["capture"] and not resident["measurements"].get("graph_replays"):
                    raise ValueError("Calibration requires actual graph replay.")
            else:
                actual = stats["solves"] > 0
            if actual != (device == "gpu") or stats["plans"] != stats["frees"]:
                raise ValueError("Missing device execution or unreleased sparse plan.")
            values = {k: np.asarray(v).copy() for k, v in observe(result).items()}
            if not values or any(not v.size or v.dtype.kind not in "fiu" or not np.isfinite(v).all()
                                 for v in values.values()):
                raise ValueError("Supply nonempty finite numerical observables.")
            if reference is None:
                reference = values
            if values.keys() != reference.keys():
                raise ValueError("The calibration observables changed.")
            for k, v in values.items():
                if v.shape != reference[k].shape:
                    raise ValueError("The calibration field shape changed.")
                np.testing.assert_allclose(v, reference[k], rtol=1.e-9, atol=1.e-10, equal_nan=False)
            if i:
                timings[device].append(elapsed)
            # A model registers its Steps, and their execution contexts own the
            # model. Reclaim these cycles before sampling the next trial's free
            # memory. Leave caller-owned Steps and the CUDA allocator intact.
            del result, step
            gc.collect()
    if machine != _machine(hardware(probe_gpu=True)):
        raise RuntimeError("Calibration hardware or runtime changed.")
    winner = _winner(timings["cpu"], timings["gpu"])
    row = dict(schema=_SCHEMA, created=time(), workload=key, machine=machine, verified=True,
               cpu_ms=timings["cpu"], gpu_ms=timings["gpu"], free_bytes=free)
    atomic_write_text(_root() / (key + ".json"), json.dumps(row, allow_nan=False))
    return dict(row, selected=winner)
