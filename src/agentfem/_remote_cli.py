# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI policy only. SSH and WSL share the installed handoff worker."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import sys
import tomllib

from ._cli_entry import _positive_finite_float

_ACTIONS = {
    "check": "Check a target without uploading files or running the case.",
    "run": "Run a trusted project and return its result. Pass case arguments after --.",
    "status": "Look up a request without starting or downloading anything.",
    "fetch": "Return a verified result by ID, without a new solve.",
    "cancel": "Ask the target to stop the specified job and report its actual state.",
}


def configure(commands):
    remote = commands.add_parser(
        "remote", help="Run a project on a configured SSH host or WSL2 distribution.",
        description="Use a trusted target from ~/.agentfem/targets.toml. Only run can start a job.",
        epilog='In [lab] set ssh="compute" or wsl="Ubuntu", python="/opt/af/bin/python" '
               'and root="/home/me/jobs" on separate lines. Example: agentfem remote run lab beam-01.',
    )
    actions = remote.add_subparsers(dest="action", required=True)
    for action, help_text in _ACTIONS.items():
        cmd = actions.add_parser(action, help=help_text, description=help_text, allow_abbrev=False)
        cmd.add_argument("target", help="Target name from your targets.toml.")
        if action != "check":
            cmd.add_argument("request", metavar="ID", help="One lowercase ID per job. Keep it after disconnects.")
        if action in ("run", "check", "fetch", "status"):
            cmd.add_argument("--project", help=(
                "Local directory for the suggested fetch command. Status does not open it."
                if action == "status" else "Project directory (default: current project)."
            ))
        if action in ("run", "check"):
            cmd.add_argument("--asset", action="append", default=[], metavar="FILE",
                             help="Extra input relative to the project. Repeat per file.")
        if action == "check":
            cmd.add_argument("--require-runtime", action="append", default=[], metavar="NAME")
        if action == "run":
            cmd.add_argument("--timeout", type=_positive_finite_float, metavar="SECONDS",
                             help="Stop the remote solve after this many seconds.")
        if action in ("run", "fetch"):
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--wait", type=_positive_finite_float, default=300, metavar="SECONDS",
                               help="Client wait limit (default: 300 s). Does not cancel the job.")
            if action == "run":
                group.add_argument("--detach", action="store_true", help="Return after submission.")
        cmd.add_argument("--json", action="store_true", help="Print a JSON record.")


def _target(name):
    from ._handoff_ssh import Target
    from ._handoff_wsl import WSLTarget

    # Never discover a server or SSH configuration from a downloaded project.
    path = Path(os.environ.get("AGENTFEM_TARGETS", Path.home() / ".agentfem" / "targets.toml"))
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"AFM-REMOTE-CONFIG: set an absolute targets file; expected {path}")
    try:
        # Windows PowerShell 5.1 writes a UTF-8 BOM by default with -Encoding utf8.
        profile = tomllib.loads(path.read_text(encoding="utf-8-sig")).get(name)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"AFM-REMOTE-CONFIG: cannot read UTF-8 TOML from {path}") from exc
    if not isinstance(profile, dict) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"AFM-REMOTE-CONFIG: no valid [{name}] target in {path}")
    allowed = {"ssh", "wsl", "python", "root", "ssh_config", "threads",
               "max_upload_bytes", "max_download_bytes"}
    if (profile.keys() - allowed or ("ssh" in profile) == ("wsl" in profile)
            or not all(isinstance(profile.get(k), str) for k in ("python", "root"))):
        raise ValueError("AFM-REMOTE-CONFIG: use ssh or wsl, python and root; check unknown keys")
    factory, key = (WSLTarget, "wsl") if "wsl" in profile else (Target, "ssh")
    host = profile.pop(key)
    config = profile.pop("ssh_config", None)
    if not isinstance(host, str) or (config is not None and (
            not isinstance(config, str) or not Path(config).is_absolute())):
        raise ValueError("AFM-REMOTE-CONFIG: expected a host name and an absolute SSH config path")
    return factory(host, config=config, **profile)


def _state(state):
    receipt = state.get("receipt", {})
    return {**{k: state[k] for k in ("status", "cancel_requested", "exit_code", "resources",
                                     "log", "launch_error") if k in state},
            **{k: receipt[k] for k in ("run_id", "project", "threads", "timeout_seconds") if k in receipt}}


def _invoke(args):
    from .project import ProjectConfig, discover

    target = _target(args.target)
    if args.action in ("check", "run", "fetch"):
        if args.project is not None and not Path(args.project).expanduser().is_dir():
            raise ValueError("AFM-REMOTE-PROJECT: --project must name an existing project directory")
        project = ProjectConfig.load(args.project) if args.project is not None else discover()
    if args.action == "check":
        reply = target.check(project.root, requires=args.require_runtime, assets=args.asset)
        return {**reply, "status": reply["preflight"]}
    if args.action == "run":
        options = dict(assets=args.asset, arguments=getattr(args, "case_arguments", ()),
                       timeout=args.timeout)
        if args.detach:
            receipt = target.submit(project.root, args.request, **options)
            return _state(target.status(receipt))
        return target.run(project.root, args.request, wait=args.wait, **options)

    state = target.status(args.request)
    if args.action == "status" or state["status"] == "not_found":
        return _state(state)
    receipt = state["receipt"]
    if args.action == "cancel":
        return _state(target.cancel(receipt))
    return target.recover(project.root, receipt, wait=args.wait)


def _follow_up(args, action):
    """Carry the caller's local project through status to fetch, even after a cwd change."""
    command = ["agentfem", "remote", action, args.target, args.request]
    project = getattr(args, "project", None)
    if project:
        command.extend(["--project", str(Path(os.path.expanduser(project)).absolute())])
    return command


def _display(command):
    if os.name != "nt":
        return shlex.join(command)
    # PowerShell single-quoted literals preserve spaces, dollar signs and apostrophes.
    return " ".join(word if re.fullmatch(r"[\w.-]+", word) else "'" + word.replace("'", "''") + "'"
                    for word in command)


def execute(args, emit):
    request = getattr(args, "request", None)
    record = {"action": args.action, "target": args.target, "request": request}
    if args.action in ("run", "fetch") and not args.json and sys.stderr.isatty():
        print(f"{args.target} / {request}: connecting…  "
              f"Reconnect with: {_display(_follow_up(args, 'status'))}",
              file=sys.stderr, flush=True)
    try:
        record.update(_invoke(args))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError, KeyboardInterrupt) as exc:
        message = str(exc) or "Interrupted locally."
        code = message.partition(":")[0]
        if not re.fullmatch("AFM-[A-Z0-9-]+", code):
            code = "AFM-REMOTE-ERROR"
        unknown = isinstance(exc, (ConnectionError, TimeoutError, KeyboardInterrupt))
        record.update(status="unconfirmed" if unknown else "failed",
                      error={"code": code, "message": message})
    record.update(schema="agentfem.remote", schema_version="0.1.0")
    status = record["status"]
    lines = [f"{args.target}{' / ' + request if request else ''}: {status}"]
    if "error" in record:
        lines.append(record["error"]["message"])
    if args.action == "check" and "preflight" in record:
        lines += [f"{record['system']} · {record['input_files']} input files · "
                  f"{record['input_bytes']} bytes. Model not run.", *record["project_errors"]]
        if not record["solver_ready"]:
            lines.append("Solver not ready. Run agentfem doctor on the target.")
        lines.extend(f"{row['name']}: {row['status']}. {row['next_action']}" for row in record["requirements"]
                     if row["status"] != "available")
    if record.get("record"):
        lines.append(record["record"])
    elif request and status in {"unconfirmed", "running", "completed", "partial"}:
        action = "status" if status in {"unconfirmed", "running"} else "fetch"
        record["next"] = _follow_up(args, action)
        lines.append(_display(record["next"]))
    elif record.get("log"):
        lines.append("Target log: " + record["log"])
    emit(record, as_json=args.json, human="\n".join(lines))
    if args.action == "cancel":
        return 0 if status == "cancelled" else 1
    if status == "cancelled" and args.action == "status":
        return 0
    return 0 if status in {"passed", "completed", "running"} else 1
