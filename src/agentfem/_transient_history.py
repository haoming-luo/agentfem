# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind accepted measurements once per run and identify them across restarts."""

from time import perf_counter

import numpy as np

from . import checkpointing
from .provenance import collective_call, collective_canonical_record, content_fingerprint


def _field(step):
    return step.current if hasattr(step, "current") else step.state.u


def _describe(request):
    if hasattr(request, "summary"):
        return request.summary()
    return {"kind": type(request).__qualname__, "name": request.name}


def history_selection(step, *, portable, requests=None):
    """Persist declarations, not user callables or partition-local objects."""
    if requests is None:
        requests = step.history_requests
        # A copy made just after load has not rebound its user observations.
        # Preserve the source identity; never silently replace it with {}.
        if not requests:
            saved = getattr(step, "_restart_history", None)
            if saved and saved["channels"] and portable and not saved["portable"]:
                raise ValueError("Bind the checkpoint history before exporting a portable copy.")
            return saved
    field = _field(step)
    keys, channels = {}, {}
    for request in requests:
        row = dict(_describe(request))
        row.pop("description", None)
        # The initial sample is already in the saved curve, not a new input.
        row.pop("initial", None)
        rows = getattr(request, "_observed_dofs", None)
        if rows is not None:
            row["dofs"] = checkpointing._selection_fingerprint(
                field, rows(), portable=portable, keys=keys)
        channels[request.name] = row
    return {"portable": bool(portable), "channels": channels}


def _check_restart(step, requests):
    saved = getattr(step, "_restart_history", None)
    if saved is None:  # Pre-contract checkpoints keep the original name checks.
        return
    expected = saved["channels"]
    actual = history_selection(step, portable=saved["portable"], requests=requests)["channels"]
    for name in sorted(set(expected) | set(actual)):
        if content_fingerprint(expected.get(name)) != content_fingerprint(actual.get(name)):
            raise RuntimeError(
                f"Transient checkpoint history {name!r} differs. Reuse the same history requests "
                "with matching selection, field, component and units."
            )


def _validate_transient_history(selected):
    names = [str(getattr(request, "name", "")) for request in selected]
    if any(not name for name in names):
        raise ValueError("Every transient history request requires a name.")
    if len(set(names)) != len(names):
        raise ValueError("Transient history request names must be unique.")


def configure_history(step, requests):
    """Bind the same immutable observation plan on every rank before advancing."""
    require_observed(step)
    context = getattr(step, "execution_context", None)
    current = tuple(step.history_requests)
    selected = tuple(requests) or tuple(getattr(context, "configured_history", ())) or current
    comm = _field(step).function_space.mesh.comm
    if comm.size > 1:
        def plan():
            return {
                "history_every": getattr(step, "history_every", 1),
                "channels": [(type(r).__qualname__, _describe(r)) for r in selected],
            }

        record = collective_call(plan, comm=comm, label="Transient observation plan")
        collective_canonical_record(record, comm=comm, label="Transient observation plan")

    def validate():
        _validate_transient_history(selected)
        if current and current != selected:
            raise RuntimeError("Transient history requests are fixed after execution begins; "
                               "continue with the same request objects.")
        model = getattr(context, "model", None)
        for request in selected:
            validate_units = getattr(request, "_validate_model_units", None)
            if validate_units is not None:
                validate_units(getattr(model, "unit_system", None))

    if selected:
        collective_call(validate, comm=comm, label="Transient history requests")
        for request in selected:
            validate_step = getattr(request, "validate_transient", None)
            if validate_step is not None:
                validate_step(step)
    _check_restart(step, selected)
    step.history_requests = selected


def require_observed(step):
    """A committed station cannot safely replay a user's external side effects."""
    missed = getattr(step, "_failed_observation", None)
    if missed is not None:
        raise RuntimeError(
            f"Incomplete observation at accepted step {missed}. "
            "Start a fresh step or restore an earlier checkpoint into a fresh step."
        )


def emit_frame(step, on_frame, info):
    try:
        on_frame(info)
    except BaseException:
        step._failed_observation = step.completed_steps
        raise


def observe_station(step, time_value, *, info=None, stop_when=None):
    """Record an accepted state before a stop decision. Do not replay a failed station."""
    store = info is None or info.index % int(getattr(step, "history_every", 1)) == 0 or info.index == step.steps
    try:
        record_history(step, time_value, store=store or stop_when is not None)
        if stop_when is None:
            return
        decision = stop_when(info)
        if not isinstance(decision, (bool, np.bool_)):
            raise TypeError("stop_when must return a boolean.")
        step.stopped_by_event = bool(decision)
        if not decision and not store and step.history_records and step.history_records[-1]["time"] == time_value:
            step.history_records.pop()
    except BaseException:
        step._failed_observation = step.completed_steps
        raise


def record_history(
    step,
    time_value: float,
    *,
    store: bool = True,
) -> None:
    """Advance history monitors every increment and store at their cadence.

    Stateful scientific ledgers, notably external work, must consume every
    accepted increment. ``history_every`` controls retained records only; it
    must never change the computed balance merely by changing output cadence.
    """

    monitor = getattr(step, "history_monitor", None)
    requests = tuple(getattr(step, "history_requests", ()))
    if monitor is None and not requests:
        return
    selected_time = float(time_value)
    if (
        store
        and step.history_records
        and step.history_records[-1]["time"] == selected_time
    ):
        # A pause or checkpoint write keeps the live ledger. Rebuilding it
        # here would reassemble material forces at an already accepted time.
        if getattr(step, "_history_restore_pending", False):
            monitor.restore(step.history_records[-1])
            step._history_restore_pending = False
        return
    values = {}
    monitor_started = perf_counter()
    if monitor is not None:
        if hasattr(step, 'current'):
            values.update(monitor.evaluate(step.current))
        else:
            monitor_kwargs = {
                "displacement": step.state.u,
                "velocity": step.state.v,
            }
            if getattr(monitor, "accepts_accepted_residual", False):
                monitor_kwargs["residual_owned"] = (
                    None
                    if step.completed_steps == 0
                    else getattr(
                        step.integrator,
                        "last_residual_owned",
                        None,
                    )
                )
            if not store and hasattr(monitor, "advance"):
                monitor.advance(**monitor_kwargs)
            elif hasattr(monitor, "evaluate"):
                values.update(monitor.evaluate(**monitor_kwargs))
            else:
                values.update(monitor(step, selected_time))
    performance = getattr(step, "performance", None)
    if monitor is not None and performance is not None:
        performance.add(
            "history_snapshot" if store else "history_advance",
            perf_counter() - monitor_started,
        )
    if not store:
        for request in requests:
            advance = getattr(request, "advance_transient", None)
            if advance is not None:
                advance(step, selected_time)
        return
    for request in requests:
        if not hasattr(request, "evaluate_transient"):
            raise TypeError(
                f"History request {type(request).__name__} cannot be evaluated "
                "during a transient Step."
            )
        name = str(request.name)
        if name == "time" or name in values:
            raise ValueError(
                f"Transient history name {name!r} conflicts with an existing "
                "history channel."
            )
    if requests:
        from .results.dynamic_history import _transient_samples
        samples = _transient_samples(requests, step, selected_time)
        for request, value in zip(requests, samples, strict=True):
            values[str(request.name)] = value
    frame = {"time": selected_time}
    for name, value in values.items():
        selected = float(value)
        if not np.isfinite(selected):
            raise ValueError(f"Transient history {name!r} is not finite.")
        frame[str(name)] = selected
    if step.history_records:
        expected = set(step.history_records[0])
        actual = set(frame)
        if actual != expected:
            raise RuntimeError(
                "Transient history channels changed after the analysis began: "
                f"expected {tuple(sorted(expected))}, received "
                f"{tuple(sorted(actual))}. When restarting, pass "
                "the same history requests used by the original Step."
            )
    if len(frame) > 1:
        step.history_records.append(frame)
