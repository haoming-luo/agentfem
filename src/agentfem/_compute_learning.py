# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Learn from separate, user-requested solves. Never replay a user's Step."""

from functools import wraps
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, time

from . import _compute_profile as profile
from ._compute_workloads import fields as _observables

# Warm on CPU, confirm the repeat on CPU, then warm on GPU. Timed pairs
# alternate order. An overlap cannot be undone by adding more samples.
_ORDER = ("cpu", "cpu", "gpu", "gpu", "gpu", "cpu", "cpu", "gpu")
_SCHEMA = "agentfem.observed.v1"


def available(resident):
    """A cheap hint only. The numerical probe still has to pass."""
    if os.getenv("AGENTFEM_AUTO_LEARN") == "0" or os.getenv("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return False
    try:
        if sys.platform == "win32":
            driver = (Path(os.environ["SystemRoot"]) / "System32/nvcuda.dll").is_file()
        else:
            driver = sys.platform == "linux" and any(
                Path(name).exists() for name in ("/dev/nvidiactl", "/dev/nvidia0", "/dev/dxg")
            )
        return driver and find_spec("torch" if resident else "nvmath") is not None
    except (OSError, ImportError, KeyError, ValueError):
        return False


def _path(key):
    # Bound disk usage even for parameter sweeps. Verify the full key on read.
    return profile._root() / "observed" / (key[:3] + ".json")


def _read(key):
    try:
        with _path(key).open("rb") as src:
            content = src.read(8193)
        if len(content) > 8192:
            return None
        row = json.loads(content)
        if not isinstance(row, dict):
            return None
        checksum = row.pop("digest")
        if (checksum == profile._digest(row) and row["schema"] == _SCHEMA and row["key"] == key
                and 0 <= time() - row["created"] <= 30 * 86400):
            return row
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


_WARM_ORDER = ("cpu", "gpu", "gpu", "cpu", "cpu", "gpu")
# An in-process hint points to evidence, never to a solution or a device.
_recent = {}


def _pairs(row):
    times = row["times"]
    if row.get("warm"):
        return times[0:1] + times[3:5], times[1:3] + times[5:6]
    return times[1:2] + times[5:7], times[3:5] + times[7:8]


def _hint(key, family, host):
    if not family:
        return None
    sibling = _recent.get((os.getpid(), family))
    if not sibling or key == sibling:
        return None
    record = _read(sibling)
    if (not record or record["host"] != host or record.get("family") != family
            or record.get("blocked") or record.get("slow_runs")):
        return None
    cpu, gpu = _pairs(record)
    if cpu and gpu and min(gpu) > 1.25 * max(cpu):
        return "cpu"
    if record["verified"] and profile._winner(cpu, gpu) == "gpu":
        return record


def _runtime_loaded(resident):
    # Importing either stack just to check availability defeats cold-start protection.
    return sys.modules.get("torch" if resident else "nvmath.sparse.advanced") is not None


def plan(identity, base, *, resident=False):
    """Only the timing schedule may transfer. A new right-hand side starts on CPU."""
    if identity is None:
        return None
    key, family = identity
    host = profile._machine(profile.hardware())
    row = _read(key)
    if row and row["host"] != host:
        row = None
    hint = _hint(key, family, host) if not row else None
    warm = bool(row.get("warm") if row else isinstance(hint, dict))
    order = _WARM_ORDER if warm else _ORDER
    times = row["times"] if row else []
    n = len(times)
    if n > len(order) or any(type(x) not in (float, int) or not 0 < x < math.inf for x in times):
        return None
    evidence = dict(workload=base, observations=n)
    if hint == "cpu":
        return dict(evidence, reason="similar_cpu_gain")
    if warm:
        evidence["reused_schedule"] = True
    if row and row.get("blocked"):
        return dict(evidence, reason="observation_rejected")
    if row and row.get("slow_runs", 0) >= 2:
        return dict(evidence, reason="gain_lost")
    cpu, gpu = _pairs(row) if row else ([], [])
    if gpu and not profile._stable_gain(cpu, gpu):
        return dict(evidence, reason="no_stable_gain")
    trial = dict(key=key, host=host, previous=profile._digest(row), family=family, warm=warm)
    if warm and not row:
        trial.update(machine=hint["machine"], free=hint["free_bytes"])
    if n == len(order) or order[n] == "gpu":
        # One second of useful work over the sampling horizon is the minimum
        # budget for opening a cold optional stack. Ignore first-CPU JIT time.
        if not gpu and cpu and cpu[0] * len(_ORDER) < 1000 and not _runtime_loaded(resident):
            return dict(evidence, reason="cold_start_budget")
        info = profile.hardware(probe_gpu=True)
        if info["gpu"]["status"] != "visible":
            return dict(evidence, reason="device_unavailable")
        machine = profile._machine(info)
        if (warm or n > 2) and machine != row["machine"]:
            return dict(evidence, reason="hardware_changed")
        free = info["gpu"]["free_bytes"]
        if (warm or gpu) and (type(row["free_bytes"]) is not int or not 0 < row["free_bytes"] <= free):
            return dict(evidence, reason="less_free_memory")
        trial.update(machine=machine, free=free)
        if n == len(order):
            if profile._winner(cpu, gpu) == "gpu" and row["verified"] is True:
                return dict(evidence, reason="verified_local_gain", pairs=len(cpu), learning=trial,
                            cpu_ms=median(cpu), gpu_ms=median(gpu))
            return None
    return dict(evidence, learning=trial, reason="observing_gpu" if order[n] == "gpu" else "uncalibrated")


def _signatures(fields):
    """Two staggered grids. A boundary miss can decline promotion, never relax tolerance."""
    import numpy as np
    from .time._resident_state import fingerprint

    grids = [[], []]
    for value in fields:
        x = np.asarray(value, dtype=np.float64)
        if not x.size or not np.isfinite(x).all():
            raise ValueError("Empty or non-finite field")
        # A common bin implies |dx| <= 1e-10 + 1e-9 |x|, including near zero.
        scaled = np.arcsinh(x / .1) / 9.e-10
        if not np.isfinite(scaled).all():
            raise ValueError("Field outside the signature range")
        for offset, grid in zip((0., .5), grids):
            grid.append(fingerprint(np.floor(scaled + offset).astype(np.int64)))
    return [profile._digest(grid) for grid in grids]


def _save(trial, *, signatures=None, elapsed=None):
    """Never combine stale partial records or count two solves of the same Step."""
    from ._atomic_text import atomic_write_text
    key = trial["key"]
    row = _read(key)
    if row and row["host"] != trial["host"]:
        row = None
    if profile._digest(row) != trial["previous"]:
        return "superseded"
    if not row:
        row = dict(schema=_SCHEMA, key=key, host=trial["host"], created=time(),
                   reference=signatures, times=[], verified=False, family=trial["family"], warm=trial["warm"])
        if trial["warm"]:
            row.update(machine=trial["machine"], free_bytes=trial["free"])
    status = "recorded"
    if (not signatures or not set(row["reference"]).intersection(signatures)
            or not 0 < elapsed < math.inf):
        row["blocked"] = True
        status = "rejected"
    elif row["verified"]:
        # Distinguish a single scheduling hiccup from a persistent loss of
        # benefit, e.g. short-lived processes now paying CUDA startup each time.
        cpu, _ = _pairs(row)
        if profile._stable_gain(cpu, [elapsed]):
            if not row.get("slow_runs"):
                return "confirmed"
            row.pop("slow_runs")
            status = "confirmed"
        else:
            row["slow_runs"] = row.get("slow_runs", 0) + 1
            status = "slow" if row["slow_runs"] == 1 else "gain_lost"
    else:
        order = _WARM_ORDER if row["warm"] else _ORDER
        device = order[len(row["times"])]
        row["times"].append(elapsed)
        if device == "gpu":
            row.update(machine=trial["machine"], free_bytes=min(row.get("free_bytes", trial["free"]), trial["free"]))
        row["verified"] = len(row["times"]) == len(order)
    row["digest"] = profile._digest(row)
    atomic_write_text(_path(key), json.dumps(row, allow_nan=False))
    cpu, gpu = _pairs(row)
    if (trial["family"] and not row.get("blocked") and gpu
            and (row["verified"] or min(gpu) > 1.25 * max(cpu))):
        family = os.getpid(), trial["family"]
        if family not in _recent and len(_recent) >= 128:
            _recent.pop(next(iter(_recent)))
        _recent[family] = key
    return status


def reject(trial):
    try:
        _save(trial)
    except Exception:
        # Never mask a solver failure with a secondary cache error.
        pass


def _measured(solve, step, trial, decision):
    started = perf_counter()
    try:
        result = solve(step)
    except Exception:
        reject(trial)
        raise
    elapsed = (perf_counter() - started + trial["build_seconds"]) * 1000
    try:
        fields = _observables(step, result, decision["selected"] == "gpu", decision["operation"])
        status = _save(trial, signatures=_signatures(fields), elapsed=elapsed)
    except (ValueError, ArithmeticError, KeyError, RuntimeError):
        reject(trial)
        status = "rejected"
    except Exception:
        status = "unavailable"
    result.metadata["compute_observation"] = dict(status=status, elapsed_ms=elapsed)
    return result


def observed(solve_result):
    """Attach evidence only after all provider publication and checks finish."""
    @wraps(solve_result)
    def measured(step, *args, **kwargs):
        context = getattr(step, "execution_context", None)
        trial = getattr(context, "_observation", None)
        if (not trial or args or kwargs or getattr(step, "completed_steps", 0)
                or getattr(step, "accepted_increments", ())):
            return solve_result(step, *args, **kwargs)
        return _measured(solve_result, step, trial, context.compute)
    return measured


def observed_system(solve_result):
    """A stand-alone K/F problem has no Step provider. Share the same gate."""
    @wraps(solve_result)
    def measured(problem, *args, **kwargs):
        if (args or kwargs.keys() - {"name"} or problem.solver_options is not None
                or profile._measuring.get() or not available(False)):
            return solve_result(problem, *args, **kwargs)
        from . import _compute_workloads, _compute_policy
        started = perf_counter()
        try:
            identity = _compute_workloads.linear(problem)
            choice = plan(identity, identity[0]) if identity else None
        except Exception:
            choice = None
        if not choice:
            return solve_result(problem, **kwargs)
        from dataclasses import replace
        trial = choice.pop("learning", None)
        candidate = problem
        gpu = choice["reason"] in ("observing_gpu", "verified_local_gain")
        if gpu:
            failure = _compute_policy.probe_failure("nvidia_cudss", trial)
            if failure:
                choice.update(reason="device_probe_" + failure["status"])
                gpu, trial = False, None
            else:
                candidate = replace(problem, solver_options=_compute_policy.cuda_solver("direct"))
        decision = dict(choice, requested="auto", operation="linear_system", selected="gpu" if gpu else "cpu")
        if trial:
            trial["build_seconds"] = perf_counter() - started
            result = _measured(lambda p: solve_result(p, **kwargs), candidate, trial, decision)
        else:
            result = solve_result(candidate, **kwargs)
        if candidate is not problem:
            problem.last_solve_info = candidate.last_solve_info
            problem.last_lifecycle_summary = candidate.last_lifecycle_summary
        result.metadata.setdefault("execution_context", {})["compute"] = decision
        return result
    return measured
