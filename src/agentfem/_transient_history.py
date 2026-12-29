# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind accepted measurements once per run and identify them across restarts."""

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
