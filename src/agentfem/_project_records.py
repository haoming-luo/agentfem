# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve one project observation without executing its model or rereading latest."""

import json
from pathlib import Path

from .project import RUN_SCHEMA, _latest_pointer, _record_target, discover


def _read(path):
    if not path.is_file():
        raise FileNotFoundError(f"No inspectable AgentFEM record found at {path}.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("AFM-RECORD-FORMAT: expected a JSON object")
    return record


def _has_result(record):
    return (record.get("status") in (None, "completed")
            and record.get("structured_result") is not False)


def check_run(owner, target):
    # Old files may have no identity. A known mismatch is never a match.
    metadata = target.get("metadata")
    run = metadata.get("run") if isinstance(metadata, dict) else None
    for value in (target.get("run_id"), run.get("run_id") if isinstance(run, dict) else None):
        if owner.get("run_id") and value and value != owner["run_id"]:
            raise ValueError("AFM-RECORD-IDENTITY: result and execution belong to different runs.")


def execution_summary(record, path):
    """Retain the actionable failure and a link, not tracebacks from every rank."""
    summary = {k: record[k] for k in (
        "schema", "schema_version", "project", "status", "stage", "structured_result",
        "run_id", "run_number", "run_name", "directory_name") if k in record}
    summary["record"] = str(path)
    error = record.get("error")
    if isinstance(error, dict):
        summary["error"] = {k: error[k] for k in ("stage", "rank", "type", "code") if k in error}
        summary["error"]["message"] = str(error.get("message", ""))[:512]
    return summary


def _selection(value, project_path):
    if not value or str(value).strip().lower() == "latest":
        path = _latest_pointer(discover(project_path))
    else:
        path = Path(value).expanduser().resolve()
    directory = path.is_dir()
    if directory:
        path = next((path / name for name in ("execution.json", "result.json", "latest.json")
                     if (path / name).is_file()), path)
    return _read(path), path, directory


def _is_execution(record, path):
    # Some early execution.json files carried status and error only.
    return bool(record.get("status")) and (
        record.get("schema") == RUN_SCHEMA or
        (path.name == "execution.json" and record.get("schema") is None))


def _execution_link(owner, path, *, required):
    target = (_record_target(path, owner, "execution_record")
              if owner.get("execution_record") else path.parent / "execution.json")
    if not required and not target.is_file():
        return owner, path
    execution = _read(target)
    if not _is_execution(execution, target):
        raise ValueError("AFM-RECORD-FORMAT: expected an execution record.")
    check_run(execution, owner)
    return execution, target


def load_execution(value=None, project_path=None):
    """Resolve diagnosis from a run, its result, or a project pointer."""
    record, path, _ = _selection(value, project_path)
    if _is_execution(record, path):
        return record, path
    return _execution_link(record, path, required=True)


def published_result(owner, path):
    """Follow the selected record's link, including a non-default manifest name."""
    target = _record_target(path, owner, "result_manifest")
    result = _read(target)
    check_run(owner, result)
    return result, target


def load_record(value, project_path=None, *, require_result=False):
    """Prefer terminal execution status over a result saved before a failure.

    An explicit file remains inspectable on its own. Directories and latest
    describe runs; a successful script need not have published a result.
    """
    record, path, directory = _selection(value, project_path)
    latest = record if record.get("schema") == "agentfem.latest-run" else None
    if latest and latest.get("execution_record"):
        record, path = _execution_link(latest, path, required=False)
    if (latest or directory or require_result) and record.get("schema") in (
            "agentfem.latest-run", RUN_SCHEMA):
        if _has_result(record) and record.get("result_manifest"):
            try:
                record, path = published_result(record, path)
            except FileNotFoundError:
                # Older successful scripts did not always publish a result.
                if record.get("structured_result"):
                    raise
            if latest:
                check_run(latest, record)
    if require_result and record.get("schema") != "agentfem.simulation-result":
        raise ValueError(f"AFM-RECORD-RESULT: no completed result at {path} "
                         f"(status: {record.get('status', 'unknown')}).")
    if latest and not require_result:
        for key in ("run_id", "run_name", "run_number", "directory_name"):
            if latest.get(key) is not None:
                record.setdefault(key, latest[key])
    return record, path
