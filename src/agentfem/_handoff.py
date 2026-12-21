# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Internal local-directory transport for trusted, serial AgentFEM projects."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from ._handoff_files import (
    copy_files, free_space, inputs, local, require_space, result_files, with_arguments,
)
from ._project_records import load_record
from ._result_menu import result_summary
from .project import ProjectConfig, RunContext, _write_json, new_run_id
from .provenance import _file_digest, require_runtime


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _request_dir(target, request):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", request):
        raise ValueError("AFM-HANDOFF-REQUEST: use a lowercase request ID")
    return local(Path(target).resolve(), request)


def _launch(workspace, run_id, arguments):
    command = [sys.executable, "-I", "-X", "utf8", "-m", "agentfem.cli", "run", "--json",
               "--project", str(workspace), "--run-id", run_id]
    if arguments:
        command += ["--", *arguments]
    with (workspace.parent / "run.log").open("xb") as log:
        return subprocess.run(command, cwd=workspace, stdout=log, stderr=subprocess.STDOUT,
                              check=False).returncode


def _bind(job, plan, lock):
    receipt = _read(job / "request.json")
    if (receipt["request"] != job.name or receipt["digest"] != plan["digest"]
            or receipt.get("runtime_lock") != lock or receipt["project"] != plan["project"]
            or _read(job / "inputs.json") != plan):
        raise ValueError("AFM-HANDOFF-CONFLICT: request already bound to different inputs")
    return receipt


def _run(job, receipt):
    workspace = local(job, "project/" + receipt["project"])
    config = ProjectConfig.load(local(workspace, "agentfem.toml"))
    context = RunContext.create(config, run_id=receipt["run_id"])
    if not context.output_directory.is_relative_to(config.root):
        raise ValueError("AFM-HANDOFF-PATH: output outside workspace")
    return local(config.root, context.output_directory.relative_to(config.root).as_posix())


def _job(source, target, request):
    job = _request_dir(target, request)
    if job.parent.is_relative_to(source) or source.is_relative_to(job):
        raise ValueError("AFM-HANDOFF-ROOT: isolate the target from the source")
    return job


def _budget(limit, count):
    if type(limit) is not int or limit < count:
        raise ValueError(f"AFM-HANDOFF-BUDGET: {count} new solves required")


def submit(source, target, request, *, assets=(), arguments=(), max_new_runs=1,
           expected_runtime=None):
    """Stage atomically, then launch at most once. A receipt is not success."""
    source = Path(source).resolve(strict=True)
    job = _job(source, target, request)
    return _submit(source, job, inputs(source, assets, arguments), max_new_runs,
                   _lock(expected_runtime))


def _lock(expected):
    return None if expected is None else require_runtime(expected).expected_fingerprint


def _submit(source, job, plan, limit, lock):
    if job.exists():
        return _bind(job, plan, lock)
    _budget(limit, 1)
    job.parent.mkdir(parents=True, exist_ok=True)
    require_space(job.parent, plan["input_bytes"])
    receipt = {"request": job.name, "digest": plan["digest"], "run_id": new_run_id(),
               "project": plan["project"], "runtime_lock": lock}
    with TemporaryDirectory(dir=job.parent, prefix=".stage-") as tmp:
        staging = Path(tmp)
        # Projects without an explicit name derive their identity from the folder.
        workspace = local(staging, "project/" + plan["project"])
        workspace.mkdir(parents=True)
        copy_files(source, workspace, plan["files"])
        if inputs(workspace, plan["files"], plan["arguments"]) != plan:
            raise ValueError("AFM-HANDOFF-CHANGED: staged input differs from plan")
        _write_json(staging / "request.json", receipt)
        _write_json(staging / "inputs.json", plan)
        try:
            staging.rename(job)
        except OSError:
            if not job.exists():
                raise
            return _bind(job, plan, lock)

    code = _launch(job / "project" / plan["project"], receipt["run_id"], plan["arguments"])
    outcome = {"exit_code": code, **receipt}
    if not code:
        run = _run(job, receipt)
        outcome["records"] = {name: _file_digest(local(run, name))
                              for name in ("execution.json", "result.json")
                              if (run / name).is_file()}
    _write_json(job / "exit.json", outcome)
    return receipt


def _check_records(run, records):
    if set(records) != {"execution.json", "result.json"} or any(
        _file_digest(local(run, name)) != digest for name, digest in records.items()
    ):
        raise ValueError("AFM-HANDOFF-RECORD: missing or changed publication")


def _records(job, receipt):
    if _read(job / "request.json") != receipt:
        raise ValueError("AFM-HANDOFF-CONFLICT: target request does not match")
    if not (job / "exit.json").exists():
        raise RuntimeError("AFM-HANDOFF-UNKNOWN: no confirmed exit; reconcile before retry")
    outcome = _read(job / "exit.json")
    if any(outcome.get(k) != v for k, v in receipt.items()):
        raise ValueError("AFM-HANDOFF-CONFLICT: exit belongs to another request")
    if outcome["exit_code"] != 0:
        raise RuntimeError(f"AFM-HANDOFF-FAILED: exit {outcome['exit_code']}; see {job / 'run.log'}")
    return outcome["records"]


def _verified(job, receipt, records):
    run = _run(job, receipt)
    _check_records(run, records)
    return run, *result_files(run, receipt)


def _plan(source, target, requests, assets, lock):
    base = inputs(source, assets)
    pending, ready = {}, {}
    return_bytes = 0
    for request, args in requests.items():
        job = _job(source, target, request)
        plan = with_arguments(base, args)
        if not job.exists():
            pending[job] = plan
            continue
        receipt = _bind(job, plan, lock)
        _, _, size = _verified(job, receipt, _records(job, receipt))
        return_bytes += size
        ready[request] = receipt
    report = {"new_runs": len(pending), "pending": [job.name for job in pending],
              "verified": list(ready), "verified_result_bytes": return_bytes,
              "input_bytes_to_stage": len(pending) * base["input_bytes"],
              "target_free_bytes": free_space(Path(target).resolve()),
              "peak_memory_bytes": None, "solve_seconds": None}
    return report, pending, ready


def preview(source, target, requests, *, assets=(), expected_runtime=None, budgets=None):
    """Read-only. Map explicit request IDs to case arguments; never guess runtime."""
    report, pending, _ = _plan(Path(source).resolve(strict=True), target, requests,
                               assets, _lock(expected_runtime))
    budgets = {} if budgets is None else budgets
    if set(budgets) - set(requests):
        raise ValueError("AFM-HANDOFF-BUDGET: unknown request")
    unknown, known = [], 0
    for job in pending:
        budget = budgets.get(job.name)
        if budget is None:
            unknown.append(job.name)
            continue
        if budget.get("schema") != "agentfem.resource-budget.v1":
            raise ValueError("AFM-HANDOFF-BUDGET: expected diagnostics.resource_budget")
        output = budget["output"]
        size = output["coefficient_payload_bytes"]
        if size is not None:
            if type(size) is not int or size < 0:
                raise ValueError("AFM-HANDOFF-BUDGET: invalid coefficient payload")
            known += size
        if not output["payload_complete"] or size is None:
            unknown.append(job.name)
    return {**report, "requested_runs": len(requests),
            "known_new_coefficient_bytes": known, "incomplete_payloads": unknown,
            "new_result_file_bytes": None}


def submit_batch(source, target, requests, *, assets=(), max_new_runs, expected_runtime=None):
    """Check the whole batch before dispatch. Stop on the first unconfirmed job."""
    source = Path(source).resolve(strict=True)
    lock = _lock(expected_runtime)
    report, pending, ready = _plan(source, target, requests, assets, lock)
    _budget(max_new_runs, report["new_runs"])
    require_space(Path(target).resolve(), report["input_bytes_to_stage"])
    for job, plan in pending.items():
        receipt = _submit(source, job, plan, 1, lock)
        _verified(job, receipt, _records(job, receipt))
        ready[job.name] = receipt
    return {key: ready[key] for key in requests}


def _payload(origin, staging, names, size, records):
    """Recover whole artifacts by rename, never reuse an unchecked file prefix."""
    missing = set(names)
    # Never retain a visible result.json or trust a cached filename as identity.
    cache = staging.parent / (".transfer-" + records["result.json"])
    if cache.is_symlink():
        raise ValueError("AFM-HANDOFF-LINK: transfer cache")
    artifacts = names.difference(records)

    def slot(name):
        return cache / sha256(name.encode("utf-8")).hexdigest()

    try:
        if cache.is_dir():
            for name in artifacts:
                saved = slot(name)
                path = staging / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if saved.is_symlink() or not saved.is_file():
                    continue
                try:
                    saved.rename(path)
                except FileNotFoundError:  # another fetch claimed it
                    continue
                source = origin / name
                if (path.stat().st_size == source.stat().st_size
                        and _file_digest(path) == _file_digest(source)):
                    missing.remove(name)
                    size -= path.stat().st_size
                else:
                    path.unlink()  # discard only the private, invalid scratch copy
        require_space(staging.parent, size)
        copy_files(origin, staging, missing)
    except (OSError, ValueError):
        # A broken connection may leave the source inaccessible. Revalidate
        # against the verified source on retry, not while handling this error.
        for name in artifacts:
            part = staging / name
            if part.is_file() and not part.is_symlink():
                cache.mkdir(exist_ok=True)
                part.replace(slot(name))
        raise
    finally:
        if cache.is_dir():
            try:
                cache.rmdir()
            except OSError:  # another attempt or retained payload
                pass


def fetch(target, receipt, destination):
    """Only retrieve: never dispatch, update latest, or rewrite a seal."""
    job = _request_dir(target, receipt["request"])
    records = _records(job, receipt)
    root = Path(destination).resolve()
    if root.is_relative_to(job):
        raise ValueError("AFM-HANDOFF-ROOT: return outside the job")
    run_id = receipt["run_id"]
    final = local(root, run_id)
    if not final.exists():
        origin, names, size = _verified(job, receipt, records)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".return-") as tmp:
            staging = Path(tmp)
            _payload(origin, staging, names, size, records)
            _check_records(staging, records)
            result_files(staging, receipt)
            try:
                staging.rename(final)
                return final
            except OSError:
                if not final.exists():
                    raise
    _check_records(final, records)
    result_files(final, receipt)
    return final


def run(source, target, request, *, assets=(), arguments=(), max_new_runs=1,
        expected_runtime=None):
    """One authorized action. Retry by the same ID; return the existing result summary."""
    source = Path(source).resolve(strict=True)
    plan = inputs(source, assets, arguments)
    job = _job(source, target, request)
    receipt = _submit(source, job, plan, max_new_runs, _lock(expected_runtime))
    # The user may have edited or replaced the local project during a long solve.
    if inputs(source, plan["files"], plan["arguments"]) != plan:
        raise ValueError("AFM-HANDOFF-CHANGED: source changed; retrieve by request separately")
    returned = fetch(target, receipt, ProjectConfig.load(source).output_directory)
    record, path = load_record(returned, require_result=True)
    summary = result_summary(record, path)
    convergence = ((record.get("performance") or {}).get("solver") or {}).get("convergence")
    if isinstance(convergence, dict):
        summary["solver"] = {k: convergence[k] for k in (
            "kind", "backend", "ksp_type", "pc_type", "factor_solver_type", "converged"
        ) if k in convergence}
    return summary
