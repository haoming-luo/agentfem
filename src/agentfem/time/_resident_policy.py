# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit execution policy, independent of the model and integration law."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from uuid import uuid4


@lru_cache(maxsize=1)
def _session_token(pid):
    # A fork inherits module globals, but must not inherit a calibration.
    return uuid4().hex


def timing_session():
    """Local evidence only. No persistent host identifier or device serial."""
    import os
    from ._resident_state import fingerprint
    settings = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "CUDA_VISIBLE_DEVICES", "CUDA_LAUNCH_BLOCKING")
    return fingerprint(_session_token(os.getpid()), *(os.getenv(k, "") for k in settings))


@dataclass(frozen=True)
class ResidentExecution:
    """Opt into FP64 central difference with fixed-topology batches.

    Pass as execution_kernel on an explicit solid Step. Window is the maximum
    number of increments between host observations. Output, checks and restart
    may shorten it. Use device="auto" for calibrated model-level selection.
    state_budget_bytes limits the two accepted/trial banks, not temporary or
    total device memory. With adaptive_search, rebuild contact candidates at
    observation stations once a node moves half the prescribed search budget.
    Individual windows must remain within the budget.
    """

    device: str = "auto"
    window: int = 64
    capture: bool = False
    state_budget_bytes: int | None = None
    adaptive_search: bool = False

    def __post_init__(self):
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Resident execution requires cpu, cuda or auto.")
        if type(self.window) is not int or self.window < 1:
            raise ValueError("Window must be a positive integer.")
        if type(self.capture) is not bool or (self.capture and self.device == "cpu"):
            raise ValueError("Graph capture requires CUDA and a boolean request.")
        if type(self.adaptive_search) is not bool:
            raise TypeError("adaptive_search must be a boolean.")
        budget = self.state_budget_bytes
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("Expected a positive state storage budget in bytes.")

    def summary(self):
        return dict(kind="resident", precision="float64", **asdict(self))


def workload_identity(identity, options, *, history=(), monitor=False, field_count=3):
    """Match observation cost without binding paths, device or restart identity."""
    from pathlib import Path
    from .. import __version__
    from ._resident_state import fingerprint

    policy = options["execution_kernel"]
    checkpoint = options.get("checkpoint")
    saves = () if checkpoint is None else (
        checkpoint.every, checkpoint.final, checkpoint.keep_last or 0, checkpoint.portable)
    output = options.get("output")
    progress = options.get("progress", True)
    observer = callable(progress) or hasattr(progress, "emit")
    schedule = (int(options["steps"]), int(options.get("save_every") or 0),
                int(options.get("history_every") or 1), int(options.get("print_every") or 0),
                policy.window, bool(progress), observer, monitor, options.get("status_file") is not None)
    return fingerprint(__version__, identity, float(options["dt"]), schedule, saves,
                       tuple(str(item.name) for item in history),
                       "" if output is None else Path(output).suffix.lower(),
                       0 if output is None else field_count)


def runtime_workload(step, progress):
    """A run can override the planned writer, history channels or progress callback."""
    op = step.residual
    options = dict(dt=step.dt, steps=step.steps, execution_kernel=op.policy,
                   save_every=step.save_every, history_every=step.history_every,
                   print_every=step.print_every, checkpoint=step.checkpoint_policy,
                   progress=progress, status_file=step.status_file, output=step.last_output)
    identity = workload_identity(op.body.storage.identity, options, history=step.history_requests,
                                 monitor=step.history_monitor is not None,
                                 field_count=len(step.last_output_fields))
    # A suffix can finish at the same station as a complete timed job.
    if step.completed_steps:
        from ._resident_state import fingerprint
        return fingerprint(identity, int(step.completed_steps))
    return identity


def recommend_resident(cpu, cuda, *, measurements=(), free_bytes=None):
    """Advise only, using two step_capability reports for the same workload.

    Each local measurement pairs the completed resident_execution summary
    with wall_ms, verified=True and (for CUDA) peak_bytes. Use complete
    runs from fresh Steps in one process with the same outputs and observation
    schedules. The comparison is only between the two requested resident paths.
    Never starts jobs or changes a user's selection.
    """
    import math
    from statistics import median

    host, gpu = cpu.get("execution", {}), cuda.get("execution", {})
    if not cpu.get("ready") or host.get("device") != "cpu" or not host.get("workload"):
        return dict(device=None, reason="cpu_reference_unavailable")
    decision = dict(device="cpu", workload=host["workload"], points=host["points"])
    if not cuda.get("ready") or gpu.get("device") != "cuda":
        return dict(**decision, reason="cuda_unavailable")
    if host["workload"] != gpu["workload"]:
        raise ValueError("Compare the same physics, mesh, time grid and window schedule.")
    if free_bytes is not None and (type(free_bytes) is not int or free_bytes < 0):
        raise ValueError("free_bytes must be a nonnegative integer.")
    if free_bytes is not None and free_bytes < gpu["state_bytes"]:
        return dict(**decision, reason="state_exceeds_memory")
    session = timing_session()
    if host.get("timing_session") != session or gpu.get("timing_session") != session:
        return dict(**decision, reason="different_timing_session")
    if type(gpu.get("cuda_index")) is not int:
        return dict(**decision, reason="cuda_device_unknown")
    times, peak = {"cpu": [], "cuda": []}, 0
    seen = set()
    for sample in measurements:
        report = sample["execution"]
        device = report.get("executed_device")
        trial = report.get("trial_id")
        if (device not in times or sample.get("verified") is not True
                or not isinstance(trial, str) or not trial or trial in seen
                or report.get("timing_session") != session
                or report.get("workload") != host["workload"]
                or report.get("completed") != host["increments"]
                or report.get("requested") != (host if device == "cpu" else gpu)["requested"]):
            continue
        value = sample["wall_ms"]
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0.:
            raise ValueError("Expected a finite positive measured wall time.")
        if device == "cuda":
            if report.get("cuda_index") != gpu["cuda_index"]:
                continue
            replays = report.get("measurements", {}).get("graph_replays", 0)
            if gpu["requested"]["capture"] and (type(replays) is not int or replays < 1):
                continue
            memory = sample.get("peak_bytes")
            if type(memory) is not int or memory < gpu["state_bytes"]:
                raise ValueError("Include measured CUDA peak bytes, covering at least both state banks.")
            peak = max(peak, memory)
        seen.add(trial)
        times[device].append(value)
    decision["samples"] = {k: len(v) for k, v in times.items()}
    if min(map(len, times.values())) < 3:
        return dict(**decision, reason="insufficient_local_measurements")
    decision.update(median_ms={k: median(v) for k, v in times.items()}, peak_bytes=peak)
    if free_bytes is None or free_bytes < peak:
        return dict(**decision, reason="insufficient_measured_headroom")
    # Require the observed ranges to separate before recommending a switch.
    if max(times["cuda"]) < min(times["cpu"]):
        from ..dependencies import CudaUnavailable, cuda_torch
        try:
            active = cuda_torch("resident recommendation").cuda.current_device()
        except CudaUnavailable:
            return dict(**decision, reason="cuda_unavailable")
        if active != gpu["cuda_index"]:
            return dict(**decision, reason="cuda_device_changed")
        return dict(decision, device="cuda", reason="verified_wall_time")
    return dict(**decision, reason="cpu_faster_or_overlapping")
