# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Internal local-directory transport for trusted, serial AgentFEM projects."""
from __future__ import annotations

from contextlib import suppress
import json
import math
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

from ._handoff_files import (
    copy_files, free_space, inputs, local, providers, relative, require_space, result_files, with_arguments,
)
from ._project_records import load_record
from ._result_menu import result_summary
from .project import ProjectConfig, RunContext, _write_json, new_run_id
from .provenance import _file_digest, require_runtime


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _request_id(request):
    if not isinstance(request, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", request):
        raise ValueError("AFM-HANDOFF-REQUEST: use a lowercase request ID")
    return request


def _request_dir(target, request):
    return local(Path(target).resolve(), _request_id(request))


def _command(workspace, run_id, arguments):
    command = [sys.executable, "-I", "-X", "utf8", "-m", "agentfem.cli", "run", "--json",
               "--project", str(workspace), "--run-id", run_id]
    if arguments:
        command += ["--", *arguments]
    return command


def _launch(workspace, run_id, arguments):
    command = _command(workspace, run_id, arguments)
    with (workspace.parent.parent / "run.log").open("xb") as log:
        return subprocess.run(command, cwd=workspace, stdout=log, stderr=subprocess.STDOUT,
                              check=False).returncode


def _validate_identity(receipt, request):
    if not isinstance(receipt, dict) or receipt.get("request") != request:
        raise ValueError("AFM-HANDOFF-CONFLICT: mismatched request ID")
    if len(relative(receipt.get("run_id")).parts) != 1:
        raise ValueError("AFM-HANDOFF-CONFLICT: expected one run ID")


def _validate_receipt(receipt, request, plan, *, threads=None, timeout=None):
    """Retries may omit controls but cannot silently change a claimed job."""
    _validate_identity(receipt, request)
    if receipt.get("digest") != plan["digest"] or receipt.get("project") != plan["project"]:
        raise ValueError("AFM-HANDOFF-CONFLICT: request already bound to different inputs")
    for key, supplied in (("threads", threads), ("timeout_seconds", timeout)):
        if supplied is not None and receipt.get(key) != supplied:
            raise ValueError(f"AFM-HANDOFF-CONFLICT: {key} differs for {request}; "
                             "omit it to reconnect or choose a new ID for a new run")


def _bind(job, plan, lock, *, threads=None, timeout=None):
    receipt = _read(job / "request.json")
    _validate_receipt(receipt, job.name, plan, threads=threads, timeout=timeout)
    if receipt.get("runtime_lock") != lock or _read(job / "inputs.json") != plan:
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


def _upload_budget(limit, count):
    if limit is not None and (type(limit) is not int or limit < count):
        raise ValueError(f"AFM-HANDOFF-BUDGET: {count} upload bytes required")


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
    with TemporaryDirectory(dir=job.parent, prefix=".stage-") as tmp:
        staging = Path(tmp)
        # Projects without an explicit name derive their identity from the folder.
        workspace = local(staging, "project/" + plan["project"])
        workspace.mkdir(parents=True)
        copy_files(source, workspace, plan["files"])
        return _claim(staging, job, plan, lock)


def _seconds(value, *, allow_zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError("AFM-HANDOFF-BUDGET: invalid duration in seconds")
    return value


def _claim(staging, job, plan, lock, *, launch=None, timeout=None, threads=None):
    workspace = local(staging, "project/" + plan["project"])
    for item in workspace.rglob("*"):
        if item.is_symlink() or (not item.is_dir() and (
                not item.is_file() or item.relative_to(workspace).as_posix() not in plan["files"])):
            raise ValueError("AFM-HANDOFF-CHANGED: unexpected item in staged project")
    if inputs(workspace, plan["files"], plan["arguments"]) != plan:
        raise ValueError("AFM-HANDOFF-CHANGED: staged input differs from plan")
    receipt = {"request": job.name, "digest": plan["digest"], "run_id": new_run_id(),
               "project": plan["project"], "runtime_lock": lock}
    if plan["extensions"]:
        receipt["providers"] = providers(plan["extensions"])
    if timeout is not None:
        receipt["timeout_seconds"] = _seconds(timeout)
    if threads is not None:
        if type(threads) is not int or threads < 1:
            raise ValueError("AFM-HANDOFF-BUDGET: threads must be a positive integer")
        receipt["threads"] = threads
    _write_json(staging / "request.json", receipt)
    _write_json(staging / "inputs.json", plan)
    try:
        staging.rename(job)
    except OSError:
        if not job.exists():
            raise
        return _bind(job, plan, lock, threads=threads, timeout=timeout)
    (launch or _execute)(job, receipt, plan)
    return receipt


def _execute(job, receipt, plan, *, runner=None):
    started = time.monotonic()
    args = (job / "project" / plan["project"], receipt["run_id"], plan["arguments"])
    result = runner(*args) if runner else {"exit_code": _launch(*args)}
    result.setdefault("resources", {})["wall_seconds"] = time.monotonic() - started
    outcome = {**result, **receipt}
    if outcome["exit_code"] == 0:
        run = _run(job, receipt)
        outcome["records"] = {name: _file_digest(local(run, name))
                              for name in ("execution.json", "result.json")
                              if (run / name).is_file()}
        outcome["publication"] = _publication(run, outcome["records"])
    _write_json(job / "exit.json", outcome)


def _publication(run, records):
    """A successful process can stop at a checkpoint or publish nothing."""
    if set(records) == {"execution.json", "result.json"}:
        try:
            execution, result = (_read(local(run, name)) for name in ("execution.json", "result.json"))
            if (isinstance(execution, dict) and execution.get("structured_result")
                    and execution.get("status") == "completed" and isinstance(result, dict)
                    and result.get("status") in ("completed", "partial")):
                return result["status"]
        except (OSError, ValueError):
            pass
    return "unpublished"


def _check_records(run, records):
    if set(records) != {"execution.json", "result.json"} or any(
        _file_digest(local(run, name)) != digest for name, digest in records.items()
    ):
        raise ValueError("AFM-HANDOFF-RECORD: missing or changed publication")


def _outcome(job, receipt):
    if _read(job / "request.json") != receipt:
        raise ValueError("AFM-HANDOFF-CONFLICT: target request does not match")
    if not (job / "exit.json").exists():
        raise RuntimeError("AFM-HANDOFF-UNKNOWN: no confirmed exit; reconcile before retry")
    outcome = _read(job / "exit.json")
    if any(outcome.get(k) != v for k, v in receipt.items()):
        raise ValueError("AFM-HANDOFF-CONFLICT: exit belongs to another request")
    if outcome["exit_code"] == 0 and "publication" not in outcome:
        outcome["publication"] = _publication(_run(job, receipt), outcome["records"])
    return outcome


def _raise_failure(outcome, log):
    reason = outcome.get("launch_error") or f"exit {outcome['exit_code']}"
    raise RuntimeError(f"AFM-HANDOFF-FAILED: {reason}; see {log}")


def _records(job, receipt, *, allow_partial=False):
    outcome = _outcome(job, receipt)
    if outcome["exit_code"] != 0:
        _raise_failure(outcome, job / ("worker.log" if "launch_error" in outcome else "run.log"))
    if outcome["publication"] == "partial" and not allow_partial:
        raise RuntimeError("AFM-HANDOFF-PARTIAL: retrieve the checkpoint with fetch")
    if outcome["publication"] not in ("completed", "partial"):
        raise RuntimeError("AFM-HANDOFF-UNPUBLISHED: no structured result")
    return outcome["records"]


def _verified(job, receipt, records, *, digests=None, allow_partial=False):
    run = _run(job, receipt)
    _check_records(run, records)
    return run, *result_files(run, receipt, digests=digests, allow_partial=allow_partial)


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
    return _budget_report(report, requests, budgets)


def _budget_report(report, requests, budgets):
    budgets = {} if budgets is None else budgets
    if set(budgets) - set(requests):
        raise ValueError("AFM-HANDOFF-BUDGET: unknown request")
    unknown, known = [], 0
    for request in report["pending"]:
        budget = budgets.get(request)
        if budget is None:
            unknown.append(request)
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
            unknown.append(request)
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


def _transfer_cache(root, records):
    digest = records["result.json"]
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("AFM-HANDOFF-RECORD: invalid transfer identity")
    cache = root / (".transfer-" + digest)
    if cache.is_symlink():
        raise ValueError("AFM-HANDOFF-LINK: transfer cache")
    return cache


def _slot(cache, name):
    return cache / sha256(name.encode("utf-8")).hexdigest()


def _payload(staging, names, size, records, matches, copy, prefixes):
    """Claim scratch files by rename and recheck before excluding any bytes."""
    missing = set(names)
    # Never retain a visible result.json or trust a cached filename as identity.
    cache = _transfer_cache(staging.parent, records)
    artifacts = names.difference(records)
    try:
        if cache.is_dir():
            for name in artifacts:
                saved = _slot(cache, name)
                path = staging / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if saved.is_symlink() or not saved.is_file():
                    continue
                try:
                    saved.rename(path)
                except FileNotFoundError:  # another fetch claimed it
                    continue
                if matches(name, path):
                    missing.remove(name)
                    size -= path.stat().st_size
                elif (name in prefixes and path.stat().st_nlink == 1
                      and path.stat().st_size == prefixes[name]["size"]
                      and _file_digest(path) == prefixes[name]["sha256"]):
                    # Keep it in missing. The transport still owes the tail.
                    size -= path.stat().st_size
                else:
                    path.unlink()  # discard only the private, invalid scratch copy
        require_space(staging.parent, size)
        copy(staging, missing)
    except (OSError, ValueError, KeyboardInterrupt):
        # A broken connection may leave the source inaccessible. Revalidate
        # against the verified source on retry, not while handling this error.
        for name in artifacts:
            part = staging / name
            with suppress(OSError):  # Losing scratch space must not hide the original error.
                if part.is_file() and not part.is_symlink():
                    cache.mkdir(exist_ok=True)
                    part.replace(_slot(cache, name))
        raise
    finally:
        if cache.is_dir():
            try:
                cache.rmdir()
            except OSError:  # another attempt or retained payload
                pass


def fetch(target, receipt, destination):
    """Only retrieve: never dispatch, update latest, or rewrite a seal."""
    return _fetch(target, receipt, destination, allow_partial=True)


def _fetch(target, receipt, destination, *, allow_partial=False, check_source=None):
    job = _request_dir(target, receipt["request"])
    records = _records(job, receipt, allow_partial=allow_partial)
    root = Path(destination).resolve()
    if root.is_relative_to(job):
        raise ValueError("AFM-HANDOFF-ROOT: return outside the job")
    def inventory():
        origin, names, size = _verified(job, receipt, records, allow_partial=allow_partial)

        def matches(name, path):
            source = origin / name
            return (path.stat().st_size == source.stat().st_size
                    and _file_digest(path) == _file_digest(source))

        return names, size, matches, lambda stage, files: copy_files(origin, stage, files)

    return _receive(root, receipt, records, inventory, allow_partial=allow_partial,
                    check_source=check_source)


def _receive(root, receipt, records, inventory, *, allow_partial=False, prefixes=None,
             check_source=None):
    final = local(root, receipt["run_id"])

    def verify(folder):
        _check_records(folder, records)
        verified = result_files(folder, receipt, allow_partial=allow_partial)
        # Slow transfers and verification can outlive a local edit. Bind again
        # just before publishing. An explicit fetch to a review folder has no source.
        if check_source:
            check_source()
        return verified

    return _publish(final, records, inventory, verify, prefixes)


def _restart(root, primary, records, files, copy, *, prefixes=None):
    """One checked layout for local staging and selective SFTP retrieval."""
    final = local(root, "restart-" + files[primary]["sha256"])
    names = set(files)
    total = sum(item["size"] for item in files.values())

    def matches(name, path):
        return path.stat().st_size == files[name]["size"] and _file_digest(path) == files[name]["sha256"]

    def verify(folder):
        for name in names:
            path = local(folder, name)
            if not path.is_file() or not matches(name, path):
                raise ValueError("AFM-HANDOFF-CHECKPOINT: missing or corrupt restart member")
        return names, total

    return _publish(final, records, lambda: (names, total, matches, copy), verify, prefixes) / primary


def stage_checkpoint(manifest, destination, *, artifact):
    """Prepare only the chosen restart as explicit inputs in another project."""
    from ._handoff_files import checkpoint_files

    path = Path(manifest).resolve(strict=True)
    root = Path(destination).resolve(strict=True)
    origin = path.parent
    if path.name != "result.json" or root.is_relative_to(origin):
        raise ValueError("AFM-HANDOFF-CHECKPOINT: select a result and a separate destination")
    project = ProjectConfig.load(root)
    records = {name: _file_digest(local(origin, name)) for name in ("execution.json", "result.json")}
    run = _read(path).get("metadata", {}).get("run", {})
    if run.get("project") != project.name or not run.get("run_id"):
        raise ValueError("AFM-HANDOFF-IDENTITY: checkpoint belongs to a different project")
    identity = {"run_id": run["run_id"], "project": project.name}
    digests = {}
    inventory, _ = result_files(origin, identity, digests=digests, allow_partial=True)
    primary, names = checkpoint_files(origin, artifact)
    _check_records(origin, records)
    if not names.issubset(inventory) or not names.issubset(digests):
        raise ValueError("AFM-HANDOFF-CHECKPOINT: unregistered checkpoint member")
    items = {n: {"size": local(origin, n).stat().st_size, "sha256": digests[n]} for n in names}
    prefix = "restart-" + digests[primary]
    if (project.output_directory.is_relative_to(root / prefix)
            or (root / prefix).is_relative_to(project.output_directory)):
        raise ValueError("AFM-HANDOFF-CHECKPOINT: restart conflicts with project outputs")
    state = _restart(root, primary, records, items, lambda stage, files: copy_files(origin, stage, files))
    return {"path": state.relative_to(root).as_posix(), "assets": [prefix + "/" + n for n in sorted(names)],
            "bytes": sum(item["size"] for item in items.values())}


def _publish(final, records, inventory, verify, prefixes=None):
    """A failed return must never expose a half-written result or restart."""
    root = final.parent
    if not final.exists():
        names, size, matches, copy = inventory()
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root, prefix=".return-") as tmp:
            staging = Path(tmp)
            _payload(staging, names, size, records, matches, copy, prefixes or {})
            expected, actual_size = verify(staging)
            if expected != names or actual_size != size:
                raise ValueError("AFM-HANDOFF-RECORD: received inventory differs from publication")
            try:
                staging.rename(final)
                return final
            except OSError:
                if not final.exists():
                    raise
    verify(final)
    return final


def _unchanged(source, plan):
    if inputs(source, plan["files"], plan["arguments"], check_runtime=False) != plan:
        raise ValueError("AFM-HANDOFF-CHANGED: source changed; retrieve by request separately")


def run(source, target, request, *, assets=(), arguments=(), max_new_runs=1,
        expected_runtime=None):
    """One authorized action. Retry by the same ID; return the existing result summary."""
    source = Path(source).resolve(strict=True)
    plan = inputs(source, assets, arguments)
    job = _job(source, target, request)
    receipt = _submit(source, job, plan, max_new_runs, _lock(expected_runtime))
    # The user may have edited or replaced the local project during a long solve.
    _unchanged(source, plan)
    returned = _fetch(target, receipt, ProjectConfig.load(source).output_directory,
                      check_source=lambda: _unchanged(source, plan))
    return _answer(returned, _outcome(job, receipt))


def _answer(returned, state, *, names=()):
    record, path = load_record(returned, require_result=True)
    summary = result_summary(record, path, names=names)
    summary["request"] = state.get("receipt", state)["request"]
    summary["resources"] = state.get("resources", {})
    convergence = ((record.get("performance") or {}).get("solver") or {}).get("convergence")
    if isinstance(convergence, dict):
        summary["solver"] = {k: convergence[k] for k in (
            "kind", "backend", "ksp_type", "pc_type", "factor_solver_type", "converged"
        ) if k in convergence}
    return summary
