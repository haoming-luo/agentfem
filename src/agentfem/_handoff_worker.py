# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-shot SSH endpoint for a trusted, installed POSIX compute account."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
from functools import partial
from hashlib import sha256
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

from . import _handoff as jobs
from ._handoff_files import free_space, local, portable_names, relative, require_space
from .provenance import _file_digest


def _probe():
    # Only explicit compute checks or execution requests initialize libraries.
    from .platforms import runtime_report
    from .provenance import runtime_manifest
    report = runtime_report(initialize_numerics=True)
    return report, runtime_manifest()["fingerprint"]


def _environment():
    return _probe()[1]


def _capacity(root):
    from ._resource_budget import capacity
    facts = capacity(root, root)
    groups = facts["limits"]["cgroups"]
    return {"visible_cpus": facts["visible_cpus"], "cpu_quota": facts["cpu_quota"],
            "memory_limit_bytes": min((g["limit_bytes"] for g in groups), default=None),
            "available_memory_ceiling_bytes": facts["available_memory_ceiling_bytes"],
            "advisories": [finding["code"] for finding in facts["findings"]]}


def _start(job, receipt, plan):
    # Keep the solver independent of the SSH channel. The published claim is
    # durable even when the client loses the reply to this call.
    with (job / "worker.log").open("xb") as log:
        try:
            subprocess.Popen(
                [sys.executable, "-I", "-X", "utf8", "-m", "agentfem._handoff_worker", "--execute"],
                cwd=job, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            # Only Popen can confirm that the supervisor did not start. A
            # later transport error must leave the claim available for reattach.
            message = f"{type(exc).__name__}: {exc}"[:512]
            log.write(message.encode("utf-8", errors="replace"))
            jobs._write_json(job / "exit.json", {**receipt, "exit_code": None, "launch_error": message})


def _supervise(workspace, run_id, arguments, *, receipt):
    import resource
    from ._execution_environment import THREAD_VARIABLES
    from ._run_supervisor import _observe

    job = workspace.parent.parent
    context = jobs.RunContext.create(jobs.ProjectConfig.load(workspace), run_id=run_id).prepare()
    env = os.environ.copy()
    if "threads" in receipt:
        env.update(dict.fromkeys(THREAD_VARIABLES, str(receipt["threads"])))
    with (job / "run.log").open("xb") as log:
        code, record = _observe(
            jobs._command(workspace, run_id, arguments), context, receipt.get("timeout_seconds"),
            cancel=(job / "cancel.requested").is_file, cwd=workspace,
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = {"Linux": 1024, "Darwin": 1}.get(platform.system())
    return {"exit_code": code, "child_exit": record["return_code"],
            "process_status": record["status"],
            "cancel_requested": record.get("cancel_requested", False),
            "resources": {"child_cpu_seconds": r.ru_utime + r.ru_stime,
                          "child_max_rss_bytes": int(r.ru_maxrss * scale) if scale else None}}


def _execute():
    import fcntl

    job = Path.cwd()
    receipt = jobs._read(job / "request.json")
    plan = jobs._read(job / "inputs.json")
    jobs._bind(job, plan, receipt["runtime_lock"])
    # A supervisor restart must not execute the same work twice.
    with (job / "started").open("x") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        runner = partial(_supervise, receipt=receipt)
        jobs._execute(job, receipt, plan, runner=runner)


def _running(job):
    """A PID alone can be recycled. No live lock means unknown, not failed."""
    try:
        with (job / "started").open("rb") as f:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def _state(job, receipt, wait=0):
    until = time.monotonic() + min(20, max(0, wait))
    while not (job / "exit.json").is_file():
        if time.monotonic() >= until:
            status = "running" if _running(job) else "unconfirmed"
            if not (job / "exit.json").is_file():
                return {"status": status, "receipt": receipt,
                        "cancel_requested": (job / "cancel.requested").is_file()}
            break
        time.sleep(0.2)
    outcome = jobs._outcome(job, receipt)
    state = {"receipt": receipt, "resources": outcome.get("resources", {}),
             "cancel_requested": outcome.get("cancel_requested", False)}
    if "launch_error" in outcome:
        return {**state, "status": "failed", "exit_code": None, "child_exit": None,
                "launch_error": outcome["launch_error"], "log": str(job / "worker.log")}
    if outcome["exit_code"] != 0:
        return {**state, "status": outcome.get("process_status", "failed"),
                "exit_code": outcome["exit_code"], "child_exit": outcome.get("child_exit"),
                "log": str(job / "run.log")}
    return {**state, "status": outcome["publication"], "records": outcome["records"],
            "log": str(job / "run.log")}


def _check(root, data):
    project = jobs.ProjectConfig._from_record(root, data["metadata"])
    errors = list(project._requirement_errors())
    versions = {}
    if not errors:
        try:
            versions = jobs.providers(project.extensions)
        except ValueError as exc:
            errors.append(str(exc))
    report, lock = _probe()
    rows = report.check_requirements(data["requires"])
    ready = report.solver_ready and not errors and all(
        row["status"] == "available" for row in rows)
    return {"system": platform.system(), "solver_ready": report.solver_ready,
            "runtime_lock": lock, "requirements": rows, "project_errors": errors, "providers": versions,
            "preflight": "passed" if ready else "blocked", "model_support": "unknown",
            "target_free_bytes": free_space(root), "capacity": _capacity(root)}


def _retrieve(job, data):
    op = data["op"]
    if op == "status" and "receipt" not in data:
        # Reconnect from a different client without needing a stale or edited
        # local project. Never guess by directory order or select "latest".
        if not job.exists():
            return {"request": job.name, "status": "not_found"}
        plan = jobs._read(local(job, "inputs.json"))
        lock = jobs._read(local(job, "request.json"))["runtime_lock"]
        bound = jobs._bind(job, jobs.with_arguments(plan, plan["arguments"]), lock)
        return _state(job, bound)
    receipt = data["receipt"]
    if jobs._read(job / "request.json") != receipt:
        raise ValueError("AFM-HANDOFF-CONFLICT: wrong target or receipt")
    if op == "cancel":
        state = _state(job, receipt)
        if state["status"] != "running":
            return state
        (job / "cancel.requested").touch(exist_ok=True)
        return _state(job, receipt, data["wait"])
    state = _state(job, receipt, data.get("wait", 0))
    if op == "inspect" and state["status"] == "failed" and "launch_error" not in state:
        from ._project_records import execution_summary
        from .project import RUN_SCHEMA
        path = local(jobs._run(job, receipt), "execution.json")
        if path.is_file():
            execution = jobs._read(path)
            if (execution.get("schema") != RUN_SCHEMA or
                    any(execution.get(k) != receipt[k] for k in ("run_id", "project"))):
                raise ValueError("AFM-HANDOFF-IDENTITY: wrong failure record")
            if execution.get("status") == "failed":
                state["failure"] = execution_summary(execution, path)
        return state
    if op == "status" or state["status"] not in ("completed", "partial"):
        return state
    hashes = dict(state["records"])
    run, names, size = jobs._verified(job, receipt, state["records"], digests=hashes,
                                      allow_partial=state["status"] == "partial")
    if op == "inspect":
        summary = jobs._answer(run, state, names=data["names"])
        if data.get("probe") is not None:
            from .results.inspection import probe_visualization
            source = summary.get("recommended_visualization")
            if (state["status"] != "completed" or not source or
                    Path(source).relative_to(run).as_posix() not in names):
                raise ValueError("AFM-HANDOFF-PROBE: select a completed run with registered fields")
            state["probe"] = probe_visualization(run / "result.json", **data["probe"])
        jobs._check_records(run, state["records"])
        return {**state, "summary": summary, "verified_result_bytes": size}
    if data.get("checkpoint") is not None:
        from ._handoff_files import checkpoint_files
        primary, subset = checkpoint_files(run, data["checkpoint"])
        if not subset.issubset(names):
            raise ValueError("AFM-HANDOFF-RECORD: unregistered checkpoint member")
        state.update(checkpoint=data["checkpoint"], primary=primary)
        names = subset | state["records"].keys()
        size = sum((run / name).stat().st_size for name in subset)
    if "offsets" in data:
        # Only on a retry, and only for this run's verified publication.
        prefixes = {}
        for name, count in data["offsets"].items():
            if (name not in names or name in state["records"] or type(count) is not int
                    or not 0 < count < local(run, name).stat().st_size):
                raise ValueError("AFM-HANDOFF-RECORD: invalid resume offset")
            digest = sha256()
            with local(run, name).open("rb") as stream:
                left = count
                while left:
                    block = stream.read(min(left, 1024 * 1024))
                    if not block:
                        raise ValueError("AFM-HANDOFF-RECORD: short read")
                    digest.update(block)
                    left -= len(block)
            prefixes[name] = {"size": count, "sha256": digest.hexdigest()}
        return {"records": state["records"], "prefixes": prefixes}
    return {**state, "directory": run.relative_to(job.parent).as_posix(), "bytes": size,
            "files": _inventory(run, names, hashes)}


def _inventory(run, names, hashes):
    return {name: {"size": (run / name).stat().st_size,
                   "sha256": hashes.get(name) or _file_digest(run / name)}
            for name in sorted(names)}


def _prepare(job, data):
    root, request = job.parent, job.name
    plan = data["plan"]
    jobs._budget(data["limit"], 1)
    if data.get("donor") is None:
        jobs._upload_budget(data.get("max_upload_bytes"), plan["input_bytes"])
    require_space(root, plan["input_bytes"])
    lock = _environment()
    if data.get("lock") not in (None, lock):
        raise ValueError("AFM-HANDOFF-RUNTIME: target runtime changed")
    versions = jobs.providers(plan["extensions"])
    names = portable_names(plan["files"])
    if len(relative(plan["project"]).parts) != 1:
        raise ValueError("AFM-HANDOFF-PATH: invalid project")
    root.mkdir(parents=True, exist_ok=True)
    if data.get("donor") is not None:
        # Reuse bytes only, never a writable workspace or another job's result.
        previous = jobs._request_dir(root, data["donor"])
        original = jobs._read(previous / "inputs.json")
        if jobs.with_arguments(original, plan["arguments"]) != plan:
            raise ValueError("AFM-HANDOFF-CONFLICT: different project inputs")
        bound = jobs._bind(previous, original, lock)
        if bound.get("providers", {}) != versions:
            raise ValueError("AFM-HANDOFF-PROVIDER: extension changed between jobs")
        jobs._records(previous, bound)
        origin = local(previous, "project/" + plan["project"])
        with TemporaryDirectory(dir=root, prefix=".stage-") as tmp:
            stage = Path(tmp)
            jobs.copy_files(origin, stage / "project" / plan["project"], names)
            receipt = jobs._claim(stage, job, plan, lock, launch=_start,
                                  timeout=data.get("timeout"), threads=data.get("threads"))
        return {"status": "submitted", "receipt": receipt}
    stage = root / (".upload-" + secrets.token_hex(12))
    stage.mkdir(mode=0o700)
    workspace = stage / "project" / plan["project"]
    for name in names:
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
    jobs._write_json(stage / "upload.json", {"request": request, "plan": plan, "lock": lock,
                                             "providers": versions,
                                             "timeout": data.get("timeout"), "threads": data.get("threads")})
    return {"status": "upload", "stage": stage.name}


def _finish_upload(job, data):
    root, request = job.parent, job.name
    op, plan = data["op"], data["plan"]
    if op not in {"commit", "discard"} or not re.fullmatch(r"\.upload-[0-9a-f]{24}", data["stage"]):
        raise ValueError("AFM-HANDOFF-REQUEST: invalid upload operation")
    stage = local(root, data["stage"])
    ticket = jobs._read(local(stage, "upload.json"))
    if ticket["request"] != request or ticket["plan"] != plan:
        raise ValueError("AFM-HANDOFF-CONFLICT: upload belongs to another request")
    if op == "discard":
        shutil.rmtree(stage)
        return {"status": "discarded"}
    try:
        if _environment() != ticket["lock"]:
            raise ValueError("AFM-HANDOFF-RUNTIME: target changed during transfer")
        if jobs.providers(plan["extensions"]) != ticket["providers"]:
            raise ValueError("AFM-HANDOFF-PROVIDER: extension changed during transfer")
        (stage / "upload.json").unlink()
        receipt = jobs._claim(stage, job, plan, ticket["lock"], launch=_start,
                              timeout=ticket["timeout"], threads=ticket["threads"])
        return {"status": "submitted", "receipt": receipt}
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _existing(job, data, *, verify):
    if not job.exists():
        return {"status": "new"}
    plan = data["plan"]
    receipt = jobs._read(job / "request.json")
    bound = jobs._bind(job, plan, receipt["runtime_lock"], threads=data.get("threads"),
                       timeout=data.get("timeout"))
    if data.get("lock") not in (None, bound["runtime_lock"]):
        raise ValueError("AFM-HANDOFF-RUNTIME: request has a different target lock")
    state = _state(job, bound)
    if state["status"] == "completed" and verify:
        records = state["records"]
        recovering = data.get("recovering", False)
        hashes = dict(records) if recovering else None
        run, names, size = jobs._verified(job, bound, records, digests=hashes)
        state["verified_result_bytes"] = size
        if recovering:
            state["files"] = _inventory(run, names, hashes)
    return state


def _dispatch(data):
    root = Path(data["root"]).resolve()
    op = data["op"]
    if op == "check":
        return _check(root, data)
    if op == "batch":
        # One connection, capacity probe and input inventory per batch.
        rows = {}
        for key, args in data["requests"].items():
            plan = jobs.with_arguments(data["base"], args)
            rows[key] = _existing(jobs._request_dir(root, key), {**data, "plan": plan}, verify=True)
        return {"rows": rows, "target_free_bytes": free_space(root), "capacity": _capacity(root),
                "system": platform.system()}
    job = jobs._request_dir(root, data["request"])
    if op in {"status", "inspect", "fetch", "cancel"}:
        return _retrieve(job, data)
    if op == "prepare":
        state = _existing(job, data, verify=False)
        return _prepare(job, data) if state["status"] == "new" else state
    return _finish_upload(job, data)


if __name__ == "__main__":
    # Non-interactive SSH does not source a shell activation script.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", os.defpath)
    if sys.argv[1:] == ["--execute"]:
        _execute()
    else:
        try:
            if sys.argv[1:] == ["--wsl2"] and "wsl2" not in platform.release().lower():
                raise ValueError("AFM-WSL2-KERNEL: expected a WSL2 installation")
            response = _dispatch(json.load(sys.stdin))
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            print(json.dumps({"error": str(exc)[:1024]}))
            sys.exit(1)
        print(json.dumps(response, allow_nan=False))
