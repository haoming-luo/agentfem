# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""OpenSSH adapter for a preconfigured, trusted POSIX target, not a login manager."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time

from . import _handoff as jobs
from ._handoff_files import inputs, local, portable_names, relative, with_arguments
from .project import ProjectConfig
from .provenance import _file_digest


def _absolute(value):
    path = PurePosixPath(value)
    if (path.anchor != "/" or len(path.parts) < 2 or ".." in path.parts
            or any(ord(c) < 32 or c in '"\\*?[]' for c in str(value))):
        raise ValueError("AFM-SSH-PATH: use an absolute POSIX path without glob characters")
    return str(path)


def _quote(name):
    if any(c in '"\\*?[]' or ord(c) < 32 for c in name):
        raise ValueError("AFM-SSH-PATH: invalid batch path")
    return '"' + name + '"'


def _matches(item, path):
    return path.stat().st_size == item["size"] and _file_digest(path) == item["sha256"]


def _inventory(reply, *, checkpoint=False):
    files, records = reply["files"], reply["records"]
    names = set(portable_names(files))
    if (set(records) != {"execution.json", "result.json"}
            or any(type(item.get("size")) is not int or item["size"] < 0
                   or not isinstance(item.get("sha256"), str)
                   or not re.fullmatch("[0-9a-f]{64}", item["sha256"]) for item in files.values())
            or any(k not in files or files[k]["sha256"] != h for k, h in records.items())):
        raise ValueError("AFM-HANDOFF-RECORD: inconsistent publication")
    if checkpoint:
        names.difference_update(records)
    size = sum(files[name]["size"] for name in names)
    if size != reply.get("bytes", reply.get("verified_result_bytes")):
        raise ValueError("AFM-HANDOFF-RECORD: inconsistent transfer size")
    return names


def _recoverable(target, destination, row, *, preview=False):
    """Ask for prefix hashes only when this specific run has a partial file."""
    records = row["records"]
    cache = jobs._transfer_cache(destination, records)
    if not cache.is_dir() or "files" not in row:
        return 0, {}
    size = 0
    offsets = {}
    for name in _inventory(row, checkpoint="checkpoint" in row).difference(records):
        saved = jobs._slot(cache, name)
        try:
            if saved.is_symlink() or not saved.is_file():
                continue
            info = saved.stat()
            if info.st_nlink == 1 and 0 < info.st_size < row["files"][name]["size"]:
                offsets[name] = info.st_size
            elif preview and _matches(row["files"][name], saved):
                size += info.st_size
        except FileNotFoundError:  # claimed by a concurrent fetch
            continue
    if not offsets:
        return size, {}
    receipt = row["receipt"]
    reply = target._call("fetch", receipt["request"], receipt=receipt,
                         checkpoint=row.get("checkpoint"), offsets=offsets)
    if reply.get("records") != records or set(reply.get("prefixes", {})) != set(offsets):
        raise ValueError("AFM-HANDOFF-RECORD: changed publication during recovery")
    for name, item in reply["prefixes"].items():
        if item["size"] != offsets[name] or not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError("AFM-HANDOFF-RECORD: invalid prefix")
        if preview:
            path = jobs._slot(cache, name)
            try:
                if not path.is_symlink() and _matches(item, path):
                    size += item["size"]
            except FileNotFoundError:
                pass
    return size, reply["prefixes"]


@dataclass(frozen=True)
class Target:
    host: str
    python: str
    root: str
    config: Path | None = None
    threads: int | None = None
    max_download_bytes: int | None = None
    max_upload_bytes: int | None = None

    def __post_init__(self):
        if self.threads is not None and (type(self.threads) is not int or self.threads < 1):
            raise ValueError("AFM-HANDOFF-BUDGET: threads must be a positive integer")
        for limit in (self.max_download_bytes, self.max_upload_bytes):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError("AFM-HANDOFF-BUDGET: expected a nonnegative byte limit")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", self.host):
            raise ValueError("AFM-SSH-HOST: use a configured SSH alias")
        for key in ("python", "root"):
            object.__setattr__(self, key, _absolute(getattr(self, key)))
        if self.config is not None:
            object.__setattr__(self, "config", Path(self.config).resolve(strict=True))

    _transport = "SSH"

    def _options(self):
        return [*(["-F", str(self.config)] if self.config else []),
                "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oForwardAgent=no",
                "-oClearAllForwardings=yes", "-oConnectTimeout=10",
                "-oServerAliveInterval=15", "-oServerAliveCountMax=3"]

    def _worker_command(self):
        return [self.python, "-I", "-X", "utf8", "-m", "agentfem._handoff_worker"]

    def _command(self):
        return ["ssh", *self._options(), "-T", self.host, shlex.join(self._worker_command())]

    def _call(self, op, request, **params):
        body = {"op": op, "request": jobs._request_id(request), "root": self.root, **params}
        try:
            proc = subprocess.run(self._command(),
                                  input=json.dumps(body, allow_nan=False).encode(), capture_output=True,
                                  timeout=120, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ConnectionError(f"AFM-{self._transport}-TIMEOUT: reconnect with request {request}") from exc
        except FileNotFoundError as exc:
            tool = "OpenSSH client" if self._transport == "SSH" else "wsl.exe"
            raise ValueError(f"AFM-{self._transport}-CLIENT: {tool} unavailable on this computer") from exc
        try:
            result = json.loads(proc.stdout)
        except (ValueError, UnicodeError) as exc:
            reason = proc.stderr.decode(errors="replace").strip()[-360:]
            raise ConnectionError(f"AFM-{self._transport}-CHANNEL: check {self.host} and target installation; "
                                  f"keep request {request}. {reason}") from exc
        if not isinstance(result, dict):
            raise ConnectionError(f"AFM-{self._transport}-CHANNEL: expected a worker response")
        if proc.returncode or "error" in result:
            raise RuntimeError(result.get("error", f"AFM-{self._transport}-CHANNEL: invalid response"))
        return result

    def _transfer(self, direction, folder, remote, names):
        lines = []
        for name in portable_names(names):
            path = local(folder, name)
            here, there = _quote("./" + name), _quote(remote + "/" + name)
            if direction == "get":
                path.parent.mkdir(parents=True, exist_ok=True)
                verb = "reget" if path.is_file() else "get"
                lines.append(f"{verb} {there} {here}")
            else:
                lines.append(f"put {here} {there}")
        if not lines:
            return
        try:
            proc = subprocess.run(["sftp", *self._options(), "-b", "-", self.host], cwd=folder,
                                  input=("\n".join(lines) + "\n").encode("utf-8"),
                                  capture_output=True, check=False)
        except FileNotFoundError as exc:
            if not Path(folder).is_dir():
                raise
            raise ValueError("AFM-SSH-CLIENT: OpenSSH sftp unavailable on this computer") from exc
        if proc.returncode:
            raise ConnectionError("AFM-SFTP: " + proc.stderr.decode(errors="replace")[-360:])

    def submit(self, source, request, *, assets=(), arguments=(), max_new_runs=1, lock=None,
               timeout=None):
        source = Path(source).resolve(strict=True)
        plan = inputs(source, assets, arguments, check_runtime=False)
        return self._submit(source, request, plan, max_new_runs, lock, timeout)

    def check(self, source, *, requires=(), assets=()):
        """Explicitly probe the installed target, without sending project contents."""
        project = ProjectConfig.load(source)
        plan = inputs(source, assets, check_runtime=False)
        jobs._upload_budget(self.max_upload_bytes, plan["input_bytes"])
        metadata = {
            "project": {"name": project.name, "schema_version": project.schema_version,
                        "requires_agentfem": project.requires_agentfem,
                        "requires_api": list(project.requires_api),
                        "requires_accelerators": list(project.requires_accelerators)},
            "extensions": {"required": list(project.extensions)},
        }
        reply = self._call("check", "check", metadata=metadata, requires=requires)
        return {**reply, "input_bytes": plan["input_bytes"], "input_files": len(plan["files"])}

    def _plan(self, source, requests, assets, budgets, lock, timeout=None):
        base = inputs(source, assets, check_runtime=False)
        plans = {jobs._request_id(k): with_arguments(base, args) for k, args in requests.items()}
        args = {k: p["arguments"] for k, p in plans.items()}
        destination = ProjectConfig.load(source).output_directory.resolve()
        # The target sees the input inventory and arguments, not our local
        # output inventory. Ask for per-file results only during recovery.
        recovering = any(destination.glob(".transfer-*"))
        reply = self._call("batch", "batch", base=base, requests=args, lock=lock,
                           threads=self.threads, timeout=timeout, recovering=recovering)
        rows = reply["rows"]
        if set(rows) != set(plans):
            raise ValueError("AFM-HANDOFF-CONFLICT: incomplete target inventory")
        if any(row["status"] not in {"new", "running", "unconfirmed", "completed", "failed",
                                    "partial", "unpublished", "cancelled", "timed_out"} for row in rows.values()):
            raise ValueError("AFM-HANDOFF-CONFLICT: unknown target job state")

        # Check every existing binding before any batch return or new solve.
        for key, row in rows.items():
            if row["status"] != "new":
                self._check_binding(row.get("receipt"), key, plans[key], lock, timeout)

        def selected(status):
            return [k for k in plans if rows[k]["status"] == status]

        pending, ready = selected("new"), selected("completed")
        # Never launch a new job before checking for known local conflicts.
        cached = {}
        for key in ready:
            row = rows[key]
            receipt = row["receipt"]
            existing = local(destination, receipt["run_id"])
            if existing.exists():
                jobs._check_records(existing, row["records"])
                jobs.result_files(existing, receipt)
                cached[key] = existing
        unreturned = {k: rows[k]["verified_result_bytes"] for k in ready if k not in cached}
        reusable = {k: _recoverable(self, destination, rows[k], preview=True)[0] for k in unreturned}
        remaining = {k: size - reusable[k] for k, size in unreturned.items()}
        upload = base["input_bytes"] if pending and not ready else 0
        report = {"new_runs": len(pending), "pending": pending, "verified": ready,
                  "verified_local": [k for k in ready if k in cached], "unreturned_bytes": unreturned,
                  "recoverable_bytes": reusable, "download_bytes": remaining,
                  "over_download_limit": [k for k, n in remaining.items()
                                          if self.max_download_bytes is not None and n > self.max_download_bytes],
                  "local_free_bytes": jobs.free_space(destination),
                  "unconfirmed": selected("unconfirmed"), "running": selected("running"),
                  "failed": selected("failed"), "cancelled": selected("cancelled"),
                  "partial": selected("partial"), "unpublished": selected("unpublished"),
                  "timed_out": selected("timed_out"),
                  "measured": {k: row["resources"] for k, row in rows.items() if row.get("resources")},
                  "verified_result_bytes": sum(rows[k]["verified_result_bytes"] for k in ready),
                  "capacity": reply["capacity"],
                  "target_free_bytes": reply["target_free_bytes"], "system": reply["system"],
                  "input_bytes_to_stage": len(pending) * base["input_bytes"],
                  "input_bytes_to_upload": upload,
                  "over_upload_limit": self.max_upload_bytes is not None and upload > self.max_upload_bytes,
                  "solve_seconds": None, "peak_memory_bytes": None}
        return jobs._budget_report(report, requests, budgets), plans, rows, cached

    def preview(self, source, requests, *, assets=(), budgets=None, lock=None):
        """Explicit read-only target query. Does not upload files or import the case."""
        return self._plan(source, requests, assets, budgets, lock)[0]

    def run_batch(self, source, requests, *, max_new_runs, assets=(), lock=None, wait=300,
                  timeout=None):
        """Preflight the entire batch, then run at most one new job at a time."""
        source = Path(source).resolve(strict=True)
        jobs._seconds(wait, allow_zero=True)
        if timeout is not None:
            jobs._seconds(timeout)
        report, plans, rows, cached = self._plan(source, requests, assets, None, lock, timeout)
        jobs._budget(max_new_runs, report["new_runs"])
        if report["failed"]:
            raise RuntimeError(f"AFM-HANDOFF-FAILED: inspect {report['failed']} before dispatch")
        if report["cancelled"]:
            raise RuntimeError(f"AFM-HANDOFF-CANCELLED: review {report['cancelled']} first")
        if report["timed_out"]:
            raise RuntimeError(f"AFM-HANDOFF-TIMEOUT: review {report['timed_out']} first")
        if report["partial"]:
            raise RuntimeError(f"AFM-HANDOFF-PARTIAL: fetch checkpoints for {report['partial']} first")
        if report["unpublished"]:
            raise RuntimeError(f"AFM-HANDOFF-UNPUBLISHED: inspect {report['unpublished']} first")
        unresolved = report["unconfirmed"] + report["running"]
        if unresolved:
            raise RuntimeError(f"AFM-HANDOFF-UNKNOWN: reconcile {unresolved} first")
        if report["input_bytes_to_stage"] > report["target_free_bytes"]:
            raise ValueError("AFM-HANDOFF-SPACE: insufficient target storage for batch")
        if sum(report["download_bytes"].values()) > report["local_free_bytes"]:
            raise ValueError("AFM-HANDOFF-SPACE: insufficient local storage for known returns")
        if report["over_upload_limit"] or report["over_download_limit"]:
            raise ValueError("AFM-HANDOFF-BUDGET: known transfers exceed byte limits; inspect preview")
        # The single inventory query already checked every cached publication
        # at both ends. Check the shared source once, not once per response.
        if cached:
            jobs._unchanged(source, plans[next(iter(cached))])
        answers = {key: jobs._answer(path, rows[key]) for key, path in cached.items()}
        donor = next(iter(report["verified"]), None)
        # Recover already-computed results before spending a new solve. A
        # storage or download budget failure must not trigger later jobs.
        for request in report["verified"] + report["pending"]:
            if request in cached:
                continue
            plan = plans[request]
            if rows[request]["status"] == "new":
                if donor is not None:
                    jobs._unchanged(source, plan)
                receipt = self._submit(source, request, plan, 1, lock, timeout, donor=donor)
            else:
                receipt = rows[request]["receipt"]
            answers[request] = self._return(source, plan, receipt, wait)
            if donor is None:
                donor = request
        return {key: answers[key] for key in plans}

    def _submit(self, source, request, plan, limit, lock, timeout, *, donor=None):
        jobs._budget(limit, 0)
        if timeout is not None:
            jobs._seconds(timeout)
        response = self._call("prepare", request, plan=plan, limit=limit, lock=lock,
                              timeout=timeout, donor=donor, threads=self.threads,
                              max_upload_bytes=self.max_upload_bytes)
        if response["status"] == "upload":
            stage = response["stage"]
            if not re.fullmatch(r"\.upload-[0-9a-f]{24}", stage):
                raise ValueError("AFM-SSH-PATH: invalid staging directory")
            try:
                # A previous worker may not know the allowance. Enforce both
                # ends before sending even the first file.
                jobs._upload_budget(self.max_upload_bytes, plan["input_bytes"])
                self._transfer("put", source, f"{self.root}/{stage}/project/{plan['project']}",
                               plan["files"])
            except (OSError, ValueError, KeyboardInterrupt):
                try:
                    self._call("discard", request, stage=stage, plan=plan)
                except (OSError, RuntimeError, ValueError):
                    pass  # Never mask the failed transfer with a cleanup error.
                raise
            response = self._call("commit", request, plan=plan, stage=stage)
        receipt = response.get("receipt")
        self._check_binding(receipt, request, plan, lock, timeout)
        return receipt

    def _check_binding(self, receipt, request, plan, lock, timeout):
        jobs._validate_receipt(receipt, request, plan, threads=self.threads, timeout=timeout)
        if lock is not None and lock != receipt.get("runtime_lock"):
            raise ValueError("AFM-HANDOFF-RUNTIME: request has a different target lock")

    def _job_reply(self, op, receipt, **params):
        """Bind every job response to the caller's exact receipt."""
        reply = self._call(op, receipt["request"], receipt=receipt, **params)
        if reply.get("receipt") != receipt:
            raise ValueError("AFM-HANDOFF-CONFLICT: mismatched worker reply")
        return reply

    def status(self, receipt):
        """Recover an exact request ID or check a receipt, never launch or fetch."""
        if not isinstance(receipt, str):
            return self._job_reply("status", receipt)
        reply = self._call("status", jobs._request_id(receipt))
        if reply.get("status") == "not_found" and reply.get("request") == receipt:
            return reply
        jobs._validate_identity(reply.get("receipt"), receipt)
        return reply

    def inspect(self, receipt, *, names=(), field=None, node=None, cell=None, frame=None):
        """Verify on the target; optionally read one saved display-mesh tuple."""
        if isinstance(names, str):
            names = (names,)
        names = tuple(names)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("AFM-RECORD-QUANTITY: expected exact quantity names")
        probe = None
        if any(x is not None for x in (field, node, cell, frame)):
            index = node if node is not None else cell
            if (not isinstance(field, str) or not field or (node is None) == (cell is None)
                    or type(index) is not int or index < 0 or frame is not None and type(frame) is not int):
                raise ValueError("AFM-HANDOFF-PROBE: choose a field, one node or cell, and an optional frame")
            probe = dict(field=field, node=node, cell=cell, frame=-1 if frame is None else frame)
        state = self._job_reply("inspect", receipt, names=names, probe=probe)
        if state["status"] in {"completed", "partial"}:
            summary = state.get("summary", {})
            if (summary.get("run_id") != receipt["run_id"]
                    or summary.get("status") != state["status"]
                    or summary.get("request") != receipt["request"]):
                raise ValueError("AFM-HANDOFF-IDENTITY: wrong remote summary")
            if probe:
                sample = state.get("probe", {})
                if (sample.get("source") != summary.get("recommended_visualization")
                        or sample.get("association") != ("point" if node is not None else "cell")
                        or sample.get("index") != index
                        or (probe["frame"] >= 0 and sample.get("frame") != probe["frame"])):
                    raise ValueError("AFM-HANDOFF-PROBE: missing or inconsistent reply; check target version")
        failure = state.get("failure")
        if failure is not None and (state["status"] != "failed" or
                any(failure.get(k) != receipt[k] for k in ("run_id", "project"))):
            raise ValueError("AFM-HANDOFF-IDENTITY: wrong failure record")
        return state

    def cancel(self, receipt, *, wait=5):
        """Ask the live supervisor to stop its own serial job. Report actual status."""
        return self._job_reply("cancel", receipt, wait=jobs._seconds(wait, allow_zero=True))

    def fetch(self, receipt, destination, *, wait=0):
        return self._fetch(receipt, destination, wait)[0]

    def recover(self, source, receipt, *, wait=0):
        """Explicit retrieval by receipt, even after edits to the local case."""
        plan = inputs(source, check_runtime=False)
        if receipt.get("project") != plan["project"]:
            raise ValueError("AFM-HANDOFF-CONFLICT: select the original project for this job")
        destination = ProjectConfig.load(source).output_directory
        path, state = self._fetch(receipt, destination, wait)
        return jobs._answer(path, state)

    def fetch_checkpoint(self, receipt, destination, *, artifact, wait=0):
        """Retrieve one sealed restart, not an incomplete result directory."""
        if not isinstance(artifact, str) or not artifact:
            raise ValueError("AFM-HANDOFF-CHECKPOINT: specify a restart artifact key")
        return self._fetch(receipt, destination, wait, checkpoint=artifact)[0]

    def _fetch(self, receipt, destination, wait, check_source=None, *, checkpoint=None):
        deadline = time.monotonic() + jobs._seconds(wait, allow_zero=True)
        root = Path(destination).resolve()
        cached = checkpoint is None and local(root, receipt["run_id"]).is_dir()
        while True:
            reply = self._job_reply("status" if cached else "fetch", receipt,
                                    wait=max(0, deadline - time.monotonic()), checkpoint=checkpoint)
            if reply["status"] == "partial" and check_source:
                raise RuntimeError("AFM-HANDOFF-PARTIAL: retrieve the checkpoint with fetch")
            if reply["status"] == "unpublished":
                raise RuntimeError(f"AFM-HANDOFF-UNPUBLISHED: see {reply['log']}")
            if reply["status"] in ("completed", "partial"):
                break
            if reply["status"] == "failed":
                jobs._raise_failure(reply, reply["log"])
            if reply["status"] == "cancelled":
                raise RuntimeError(f"AFM-HANDOFF-CANCELLED: see {reply['log']}")
            if reply["status"] == "timed_out":
                raise RuntimeError(f"AFM-HANDOFF-TIMEOUT: see {reply['log']}")
            if reply["status"] not in {"running", "unconfirmed"}:
                raise ValueError("AFM-HANDOFF-CONFLICT: unrecognized job state")
            if time.monotonic() >= deadline:
                raise TimeoutError("AFM-HANDOFF-UNKNOWN: no confirmed exit; retry fetch with same ID")
        records = reply["records"]
        partial = reply["status"] == "partial"
        if cached:
            existing = local(root, receipt["run_id"])
            jobs._check_records(existing, records)
            jobs.result_files(existing, receipt, allow_partial=partial)
            if check_source:
                check_source()
            return existing, reply
        files = reply["files"]
        names = _inventory(reply, checkpoint=checkpoint is not None)
        directory = reply["directory"]
        relative(directory)
        if not directory.startswith(receipt["request"] + "/project/" + receipt["project"] + "/"):
            raise ValueError("AFM-SSH-PATH: output outside the selected project")
        _, prefixes = _recoverable(self, root, reply)

        def matches(name, path):
            return _matches(files[name], path)

        def copy(stage, missing):
            # Count only members still needed after recovering whole files.
            # The ceiling is per download, not a forecast for future outputs.
            required = sum(files[name]["size"] for name in missing)
            required -= sum(item["size"] for name, item in prefixes.items()
                            if name in missing and (stage / name).is_file())
            if self.max_download_bytes is not None and required > self.max_download_bytes:
                raise ValueError(f"AFM-HANDOFF-BUDGET: {required} download bytes needed for "
                                 f"{receipt['request']}; fetch this ID with a sufficient budget")
            self._transfer("get", stage, self.root + "/" + directory, missing)

        if check_source:
            check_source()
        if checkpoint is not None:
            primary = reply.get("primary")
            if reply.get("checkpoint") != checkpoint or primary not in names:
                raise ValueError("AFM-HANDOFF-CHECKPOINT: target did not confirm this checkpoint")
            path = jobs._restart(root, primary, records, {n: files[n] for n in names}, copy,
                                 prefixes=prefixes)
        else:
            path = jobs._receive(root, receipt, records, lambda: (names, reply["bytes"], matches, copy),
                                 allow_partial=partial, prefixes=prefixes, check_source=check_source)
        return path, reply

    def run(self, source, request, *, assets=(), arguments=(), max_new_runs=1, lock=None,
            wait=300, timeout=None):
        jobs._seconds(wait, allow_zero=True)
        source = Path(source).resolve(strict=True)
        plan = inputs(source, assets, arguments, check_runtime=False)
        receipt = self._submit(source, request, plan, max_new_runs, lock, timeout)
        return self._return(source, plan, receipt, wait)

    def _return(self, source, plan, receipt, wait):
        destination = ProjectConfig.load(source).output_directory
        path, state = self._fetch(receipt, destination, wait, lambda: jobs._unchanged(source, plan))
        return jobs._answer(path, state)
