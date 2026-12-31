# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Command-line product shell for installed AgentFEM projects."""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from importlib import resources
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback

from . import __version__
from . import extensions
from . import platforms
from . import presentation
from . import provenance
from . import upgrades
from ._project_records import load_record as _load_record
from ._cli_entry import _positive_int, _positive_finite_float
from .mpi_runtime import audit_mpi_runtime, mpi_command, run_mpi_command
from .project import (
    PROJECT_FILENAME,
    RUN_SCHEMA,
    ProjectConfig,
    RunContext,
    discover,
    new_run_id,
    protect_workspace,
    workspace_report,
)


TEMPLATE_PACKAGE = "agentfem.templates"


class _DeferredMPI:
    """Keep help/version/argument parsing independent of MPI initialization.

    The first actual communicator operation still imports the real MPI module;
    no rank is guessed and no initialization error is suppressed.
    """

    def __getattr__(self, name):
        from mpi4py import MPI as runtime

        globals()["MPI"] = runtime
        return getattr(runtime, name)


MPI = _DeferredMPI()


def _json(record, *, ascii_only=False) -> str:
    return json.dumps(record, indent=2, sort_keys=True, ensure_ascii=ascii_only, allow_nan=False)


def _emit(record, *, as_json: bool, human: str | None = None) -> None:
    # Printing serial metadata does not require MPI_Init/Finalize. If a real
    # communicator is already in use, or the CLI was explicitly launched as
    # an MPI job, retain its actual rank rather than inventing rank metadata.
    runtime_active = not isinstance(MPI, _DeferredMPI) or 'mpi4py.MPI' in sys.modules
    launched = any(key in os.environ for key in (
        'OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'))
    if (runtime_active or launched) and MPI.COMM_WORLD.rank != 0:
        return
    # Windows pipes can use a legacy code page even with a Unicode console.
    # JSON escapes preserve every character without changing file exports.
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    ascii_only = encoding.lower().replace("-", "") != "utf8"
    print(human if human and not as_json else _json(record, ascii_only=ascii_only), flush=True)


def _named_paths(values: list[str], *, option: str) -> dict[str, Path]:
    """Parse repeatable ``NAME=PATH`` CLI assets without guessing identity."""

    selected: dict[str, Path] = {}
    normalized: set[str] = set()
    for value in values:
        name, separator, path = str(value).partition("=")
        name = name.strip()
        path = path.strip()
        if not separator or not name or not path:
            raise ValueError(f"{option} requires NAME=PATH; received {value!r}.")
        key = name.upper()
        if key in normalized:
            raise ValueError(f"{option} material {name!r} was supplied twice.")
        normalized.add(key)
        selected[name] = Path(path).expanduser().resolve()
    return selected


def _templates() -> tuple[str, ...]:
    root = resources.files(TEMPLATE_PACKAGE)
    return tuple(
        sorted(
            item.name
            for item in root.iterdir()
            if item.is_dir() and (item / "case.py").is_file()
        )
    )


def _copy_template(template: str, target: Path, name: str, *, force: bool) -> None:
    if template not in _templates():
        raise ValueError(f"Unknown template {template!r}. Available: {_templates()}.")
    target.mkdir(parents=True, exist_ok=True)
    occupied = tuple(item for item in target.iterdir() if item.name != ".DS_Store")
    if occupied and not force:
        raise FileExistsError(
            f"Target directory is not empty: {target}. Pass --force to add missing files."
        )
    source = resources.files(TEMPLATE_PACKAGE) / template
    for item in source.iterdir():
        if not item.is_file():
            continue
        destination = target / item.name
        if destination.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite {destination}.")
        text = (
            item.read_text(encoding="utf-8")
            .replace("{{PROJECT_NAME}}", name)
            .replace("{{AGENTFEM_VERSION}}", __version__)
        )
        # The same generated model should have the same bytes on every host.
        destination.write_text(text, encoding="utf-8", newline="\n")
    (target / "outputs").mkdir(exist_ok=True)
    gitignore = target / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("outputs/\n__pycache__/\n.agentfem-runtime/\n", encoding="utf-8")


def _project(value: str | None) -> ProjectConfig:
    return discover(value)


def _check_project(project: ProjectConfig, *, runtime: bool = False, writable: bool = False,
                   requirements=()) -> dict[str, object]:
    from ._execution_environment import execution_environment

    errors = list(project.check())
    execution = execution_environment(project=project.root, output=project.output_directory)
    storage = project.summary()["storage"]
    warnings = tuple(
        item for item in (storage.get("warning"),) if isinstance(item, str) and item
    ) + tuple(f"{item['code']}: {item['message']}" for item in execution['findings'])
    syntax = "not_checked"
    if project.entrypoint.is_file():
        try:
            ast.parse(project.entrypoint.read_text(encoding="utf-8"), filename=str(project.entrypoint))
            syntax = "valid"
        except SyntaxError as exc:
            syntax = "invalid"
            errors.append(f"{exc.filename}:{exc.lineno}:{exc.offset}: {exc.msg}")
    upgrade = upgrades.inspect_project(project)
    for item in upgrade.errors:
        message = f"{item.code}: {item.message}"
        if not any(item.message in existing for existing in errors):
            errors.append(message)
    access = None
    if writable:
        from ._project_runtime import check_write_access
        access = check_write_access(project.output_directory)
        errors.extend(f"AFM-PREFLIGHT-WRITE: {item['path']}: {item['error']}"
                      for item in access if not item['writable'])
    runtime_record = None
    assessments = []
    runtime = runtime or bool(requirements)
    if runtime:
        runtime_report = platforms.runtime_report()
        runtime_record = runtime_report.summary()
        if not runtime_report.solver_ready:
            errors.append("AFM-PREFLIGHT-RUNTIME: Numerical runtime is not ready. Run agentfem doctor.")
        if requirements:
            assessments = runtime_report.check_requirements(requirements)
            errors.extend(f"{item['code']}: {item['name']}: {item['reason']} {item['next_action']}"
                          for item in assessments if item["status"] != "available")
    return {
        "schema": "agentfem.project-check",
        "schema_version": "0.1.0",
        "status": "passed" if not errors else "failed",
        "project": project.summary(),
        "syntax": syntax,
        "errors": errors,
        "warnings": warnings,
        "runtime": runtime_record,
        "runtime_requirements": assessments,
        "model_compatibility": "not_checked",
        "write_access": access,
        "execution_environment": execution,
        "scope": "structure_syntax_and_runtime" if runtime else "structure_and_syntax_only",
        "model_executed": False,
        "upgrade_status": upgrade.status,
        "upgrade_findings": tuple(
            item.as_dict(root=project.root) for item in upgrade.findings
        ),
    }


def _format_check(record: dict[str, object]) -> str:
    if record["status"] != "passed":
        return "Project check failed:\n" + "\n".join(record["errors"])
    text = "Project check passed."
    text += "\nScope: project structure and syntax" + (
        "; numerical runtime checked." if record.get("runtime") is not None
        else "; runtime not checked (use --runtime).")
    text += "\nNo model executed; mesh, material and solver compatibility require model validation."
    if record.get("runtime_requirements"):
        text += "\nAvailable prerequisites: " + ", ".join(item["name"] for item in record["runtime_requirements"])
    if record.get("saved_review"):
        text += "\nSupplied model snapshot checked separately. Match to current case not checked."
    if record["upgrade_status"] != "current":
        count = len(record["upgrade_findings"])
        text += (
            f"\nUpgrade review recommended: {count} finding(s). "
            "Run `agentfem upgrade`."
        )
    if record.get("warnings"):
        text += "\n" + "\n".join(
            f"Warning: {warning}" for warning in record["warnings"]
        )
    return text


def _command_upgrade(args) -> int:
    project = _project(args.project)
    changed = ()
    if args.apply_safe:
        changed = upgrades.apply_safe_metadata(project)
        project = ProjectConfig.load(project.root)
    report = upgrades.inspect_project(project)
    record = report.summary()
    record["changed_files"] = tuple(str(path) for path in changed)
    if args.write_plan:
        plan_path = Path(args.write_plan).expanduser()
        if not plan_path.is_absolute():
            plan_path = project.root / plan_path
        report.write(plan_path)
        record["plan"] = str(plan_path.resolve())
    _emit(record, as_json=args.json, human=report.format())
    return 2 if report.errors else 0


def _command_workspace(args) -> int:
    """Inspect or protect the conventional installed-use project directory."""

    report = (
        protect_workspace(args.path)
        if args.protect
        else workspace_report(args.path)
    )
    record = report.summary()
    _emit(record, as_json=args.json, human=report.format())
    return 0 if report.protected or not report.under_wsl else 2


def _run_context(
    project: ProjectConfig,
    run_id: str | None,
    run_name: str | None,
    output: str | None,
) -> RunContext:
    comm = MPI.COMM_WORLD
    payload = None
    if comm.rank == 0:
        try:
            selected = RunContext.create(
                project,
                run_id=run_id or new_run_id(),
                run_name=run_name,
                output_directory=output,
                human_layout=run_id is None,
            ).prepare()
            payload = {
                "run_id": selected.run_id,
                "run_name": selected.run_name,
                "run_number": selected.run_number,
                "output_directory": str(selected.output_directory),
                "manifest_path": str(selected.manifest_path),
                "execution_path": str(selected.execution_path),
                "error": None,
            }
        except Exception as exc:
            payload = {"error": {
                "type": f"{type(exc).__module__}.{type(exc).__qualname__}",
                "message": str(exc),
            }}
    # Directory selection can fail too (invalid names, unreadable output root).
    # Keep the complete root-owned phase inside one collective outcome.
    payload = comm.bcast(payload, root=0)
    if payload["error"] is not None:
        error = payload["error"]
        raise RuntimeError(
            "Could not prepare the shared run directory: "
            f"{error['type']}: {error['message']}"
        )
    context = RunContext(
        project_root=project.root,
        project_name=project.name,
        run_id=payload["run_id"],
        output_directory=Path(payload["output_directory"]),
        manifest_path=Path(payload["manifest_path"]),
        execution_path=Path(payload["execution_path"]),
        run_name=payload["run_name"],
        run_number=payload["run_number"],
    )
    return context


def _rank_error(exc: BaseException | None, *, rank: int) -> dict[str, object] | None:
    if exc is None:
        return None
    record = {
        "rank": int(rank),
        "type": f"{type(exc).__module__}.{type(exc).__qualname__}",
        "message": str(exc),
        "traceback": traceback.format_exc(),
        "stage": "case_execution",
    }
    if isinstance(exc, SystemExit):
        record["exit_code"] = exc.code if isinstance(exc.code, int) else 1
    if isinstance(exc, KeyboardInterrupt):
        record.update(code="AFM-RUN-INTERRUPTED", message="Run interrupted before completion.")
        return record
    from .diagnostics import ComputationalFailure
    from .step_providers import StepCapabilityError, StepOptionError

    code = getattr(exc, "agentfem_code", None)
    if isinstance(code, str) and code.startswith("AFM-"):
        record["code"] = code

    if isinstance(exc, ComputationalFailure):
        details = exc.as_dict()
        record.update(details=details, code=details.get("code"),
                      stage=details.get("stage", record["stage"]))

    if isinstance(exc, StepCapabilityError):
        record["stage"] = "step_capability"
        record["details"] = exc.details()
        record["code"] = record["details"]["code"]

    if isinstance(exc, StepOptionError):
        record["stage"] = "step_options"
        record["details"] = exc.details()
        issues = record["details"]["issues"]
        if issues:
            record["code"] = issues[0]["code"]
    report = getattr(exc, "report", None)
    if report is not None and hasattr(report, "as_dict"):
        validation = report.as_dict()
        scope = str(validation.get("scope", ""))
        record["stage"] = scope if scope in {"result_observation", "output_validation"} else "model_preflight"
        record["validation"] = validation
        errors = tuple(validation.get("issues", ()))
        if errors:
            record["code"] = errors[0].get("code")
    return record


def _collect_rank_errors(comm, local_error) -> tuple[dict[str, object], ...]:
    """Collect per-rank failures before any rank can report completion."""

    return tuple(item for item in comm.allgather(local_error) if item is not None)


@contextmanager
def _case_imports(directory):
    """Do not let one project's Python helpers supply the next project's physics."""
    from types import ModuleType

    before = frozenset(sys.modules)
    try:
        yield
    finally:
        # Preserve the host's modules, native extensions and shared dependencies.
        # Limit cleanup to new Python files imported from this script directory.
        for name in sys.modules.copy().keys() - before:
            module = sys.modules.get(name)
            filename = vars(module).get("__file__") if isinstance(module, ModuleType) else None
            if isinstance(filename, str) and filename.endswith(".py"):
                path = Path(filename)
                if path.is_relative_to(directory):
                    relative = path.relative_to(directory)
                    if relative.parts[0] in {name + ".py", name.partition(".")[0]}:
                        sys.modules.pop(name, None)


@contextmanager
def _case_streams(context, rank):
    """Keep both Python and native case output out of the CLI JSON document."""
    import ctypes

    # Gmsh, PETSc and child processes can write to fd 1/2 directly. Python
    # redirection alone misses them. Drain libc before restoring the fds.
    flush = ctypes.CDLL(None).fflush if os.name == "posix" else None
    with ExitStack() as stack:
        if flush:
            flush(None)
        for fd, stream, redirect in ((1, "stdout", redirect_stdout), (2, "stderr", redirect_stderr)):
            getattr(sys, stream).flush()
            path = context.artifact(f"logs/{stream}.rank-{rank}.log")
            log = stack.enter_context(path.open("w", encoding="utf-8", buffering=1))
            saved = os.dup(fd)
            stack.callback(os.close, saved)
            stack.callback(os.dup2, saved, fd, inheritable=os.get_inheritable(fd))
            os.dup2(log.fileno(), fd)
            stack.enter_context(redirect(log))
        try:
            yield
        finally:
            if flush:
                flush(None)


def _verification_gate(record, path, required=()):
    """Read only this run's claims. Keep operational completion separate."""
    from collections import Counter

    from ._project_records import published_result
    from ._result_menu import verification_decision

    result = {}
    integrity = None
    if record["status"] == "completed" and record.get("structured_result"):
        result, manifest = published_result(record, path)
        integrity = provenance._verify_record(manifest, result).status
    report = result.get("verification") or {}
    claims = report.get("claims") or []
    counts = Counter(claim["name"] for claim in claims)
    scientific = {claim["name"] for claim in claims
                  if claim.get("kind") in ("verification", "validation")}
    missing = sorted(set(required) - scientific)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    level = report.get("trust_level")
    identity = (result.get("metadata") or {}).get("run") or {}
    passed = (integrity == "verified"
              and result.get("schema") == "agentfem.simulation-result"
              and result.get("status") == "completed"
              and bool(record.get("run_id")) and identity.get("run_id") == record["run_id"]
              and level in ("verified", "validated") and result.get("trust_level") == level
              and report.get("computed") is True and report.get("converged") is True
              and verification_decision(report) is True
              and bool(scientific) and not missing and not duplicates
              and all(claim["status"] == "passed" for claim in claims))
    return {"passed": passed, "trust_level": level,
            "result_status": result.get("status"), "integrity": integrity,
            "missing_claims": missing, "duplicate_claims": duplicates,
            "code": None if passed else "AFM-RUN-UNVERIFIED",
            "unresolved": [item["name"] for item in claims
                           if item["status"] != "passed"]}


def _completed_execution_record(context, *, require_verified=False, required_claims=()):
    """Finish root-owned operational I/O before publishing a shared status."""

    comm = MPI.COMM_WORLD
    record = {}
    outcome = None
    if comm.rank == 0:
        try:
            if not context.execution_path.is_file():
                context.write_execution("completed", structured_result=context.manifest_path.is_file())
            record = json.loads(context.execution_path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("Execution record must be a JSON object.")
            if record.get("schema") != RUN_SCHEMA or record.get("run_id") != context.run_id:
                raise ValueError("Execution record does not match the current run identity.")
            if not isinstance(record.get("status"), str) or not record["status"].strip():
                raise ValueError("Execution record requires a nonempty status.")
            outcome = {"status": record.get("status"), "error": None}
            if require_verified or required_claims:
                outcome["verification_gate"] = _verification_gate(
                    record, context.execution_path, required_claims)
        except Exception as exc:
            outcome = {"error": f"{type(exc).__name__}: {exc}"}
    outcome = comm.bcast(outcome, root=0)
    if outcome["error"] is not None:
        raise RuntimeError(f"AFM-RUN-RECORD: Could not finalize {context.execution_path}: {outcome['error']}")
    if require_verified or required_claims:
        record["verification_gate"] = outcome["verification_gate"]
    return record, outcome["status"]


def _launch_mpi(args) -> int:
    child = [
        sys.executable,
        "-m",
        "agentfem.cli",
        "run",
    ]
    if args.project:
        child.extend(("--project", args.project))
    if args.run_id:
        child.extend(("--run-id", args.run_id))
    if args.name:
        child.extend(("--name", args.name))
    if args.output:
        child.extend(("--output", args.output))
    if args.json:
        child.append("--json")
    child.extend("-v" for _ in range(args.verbose))
    if getattr(args, "require_verified", False):
        child.append("--require-verified")
    for claim in getattr(args, "require_claim", ()):
        child.append(f"--require-claim={claim}")
    if getattr(args, "trace_after", None) is not None:
        child.extend(("--trace-after", str(args.trace_after)))
    child.append("--inside-mpi")
    child.extend(args.case_arguments)
    command = mpi_command(args.mpi, child)
    return subprocess.run(command, check=False).returncode


def _command_mpi_run(args) -> int:
    """Run an arbitrary command with the launcher verified by AgentFEM."""

    child = tuple(args.child_command)
    if child and child[0] == "--":
        child = child[1:]
    if not child:
        raise ValueError("mpi-run requires a child command after `--`.")
    audit = audit_mpi_runtime()
    if MPI.COMM_WORLD.rank == 0:
        print(
            f"AgentFEM MPI: {audit.family} launcher {audit.selected_launcher} "
            f"({args.ranks} ranks)",
            flush=True,
        )
    return run_mpi_command(args.ranks, child, timeout=args.timeout)


def _command_run(args) -> int:
    case_arguments = list(args.case_arguments)
    if case_arguments and case_arguments.pop(0) != "--":
        raise ValueError("Pass case arguments after `agentfem run [options] --`.")
    if args.mpi > 1 and MPI.COMM_WORLD.size == 1 and not args.inside_mpi:
        return _launch_mpi(args)
    project = _project(args.project)
    check = _check_project(project)
    if check["status"] != "passed":
        _emit(check, as_json=args.json, human="Project check failed:\n" + "\n".join(check["errors"]))
        return 2
    extensions.load_extensions(project.extensions)
    context = _run_context(project, args.run_id, args.name, args.output)
    from ._execution_environment import execution_environment
    from .checkpointing import atomic_write_text
    execution = execution_environment(project=project.root, output=context.output_directory)
    environment_error = None
    if MPI.COMM_WORLD.rank == 0:
        try:
            path = context.artifact('execution-environment.json')
            if args.require_verified or args.require_claim:
                # The supervisor and MPI ranks share a directory. Only the
                # executing root can claim a fresh attempt, before case I/O.
                if context.execution_path.exists() or context.manifest_path.exists():
                    raise FileExistsError(context.run_id)
                path.touch(exist_ok=False)
            atomic_write_text(path, _json(execution) + '\n')
        except FileExistsError:
            environment_error = "AFM-RUN-REUSED: choose a new run ID and output directory."
        except Exception as error:
            environment_error = f"AFM-RUN-ENVIRONMENT: {error}"
    environment_error = MPI.COMM_WORLD.bcast(environment_error, root=0)
    if environment_error and environment_error.startswith("AFM-RUN-REUSED:"):
        _emit({"status": "rejected", "run_id": context.run_id,
               "verification_gate": {"passed": False, "code": "AFM-RUN-REUSED"},
               "message": environment_error}, as_json=args.json, human=environment_error)
        return 3
    if environment_error is not None:
        raise RuntimeError(environment_error)
    output_storage = context.summary()["output_storage"]
    environment = {
        **context.environment(),
        "AGENTFEM_VERBOSITY": str(int(args.verbose)),
        "AGENTFEM_CLI_MANAGED": "1",
    }
    previous_environment = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    previous_directory = Path.cwd()
    previous_argv = sys.argv
    previous_path = sys.path
    local_error = None
    try:
        os.chdir(project.root)
        # Match Python script invocation without leaking the product shell's
        # flags into application argparse, or requiring a project PYTHONPATH.
        sys.argv = [str(project.entrypoint), *case_arguments]
        sys.path = [str(project.entrypoint.parent), *previous_path]
        if MPI.COMM_WORLD.rank == 0 and not args.json:
            output = context.output_directory
            try:
                output = output.relative_to(project.root)
            except ValueError:
                pass
            print(
                f"AgentFEM · {project.name}\n"
                f"  run: {context.output_directory.name}\n"
                f"  output: {output}",
                flush=True,
            )
            printed_warnings = list(check.get("warnings", ()))
            for item in execution['findings']:
                warning = f"{item['code']}: {item['message']}"
                if warning not in printed_warnings:
                    printed_warnings.append(warning)
            for warning in printed_warnings:
                print(f"  warning: {warning}", flush=True)
            output_warning = output_storage.get("warning")
            if output_warning and output_warning not in printed_warnings:
                print(f"  warning: {output_warning}", flush=True)
        with ExitStack() as stack:
            stack.enter_context(_case_imports(project.entrypoint.parent))
            if args.json:
                stack.enter_context(_case_streams(context, MPI.COMM_WORLD.rank))
            runpy.run_path(str(project.entrypoint), run_name="__main__")
    except SystemExit as exc:
        if exc.code is not None and exc.code != 0:
            local_error = _rank_error(exc, rank=MPI.COMM_WORLD.rank)
    except (Exception, KeyboardInterrupt) as exc:
        local_error = _rank_error(exc, rank=MPI.COMM_WORLD.rank)
    finally:
        sys.argv = previous_argv
        sys.path = previous_path
        os.chdir(previous_directory)
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    from ._run_observation import phase
    phase("case_failed" if local_error else "case_returned", rank=MPI.COMM_WORLD.rank,
          directory=context.output_directory)
    rank_errors = _collect_rank_errors(MPI.COMM_WORLD, local_error)
    if rank_errors:
        primary = rank_errors[0]
        error = {
            "type": primary["type"],
            "message": primary["message"],
            "rank": primary["rank"],
            "stage": primary.get("stage", "case_execution"),
            "code": primary.get("code"),
            "traceback": primary.get("traceback"),
            "validation": primary.get("validation"),
            "rank_errors": rank_errors,
        }
        if "exit_code" in primary:
            error["exit_code"] = primary["exit_code"]
        if "details" in primary:
            error["details"] = primary["details"]
        if MPI.COMM_WORLD.rank == 0:
            context.write_execution("failed", error=error, structured_result=False)
        _emit(
            {**context.summary(), "status": "failed", "structured_result": False, "error": error},
            as_json=args.json,
            human=(
                f"Run failed on MPI rank {primary['rank']}: "
                f"{primary['type']}: {primary['message']}\n"
                f"  execution: {context.execution_path}"
            ),
        )
        return 1

    record, status = _completed_execution_record(
        context, require_verified=args.require_verified, required_claims=args.require_claim)
    result_status = ("paused; no completed scientific result published" if status == "paused"
                     else "script completed without a published SimulationResult")
    human = (
        f"Run {status} · {project.name}\n"
        f"  run: {context.output_directory.name}\n"
        f"  result: {result_status}\n"
        f"  record: {context.execution_path}"
    )
    if MPI.COMM_WORLD.rank == 0 and not context.manifest_path.is_file():
        step_report_path = context.output_directory / "report.json"
        if step_report_path.is_file():
            try:
                step_report = json.loads(step_report_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                step_report = None
            if (isinstance(step_report, dict)
                    and step_report.get("schema") == "agentfem.step-execution"
                    and step_report.get("status") == status):
                human = presentation.format_record(step_report, step_report_path)
    if MPI.COMM_WORLD.rank == 0 and status == "completed" and record.get("structured_result"):
        from ._project_records import published_result
        result_record, manifest = published_result(record, context.execution_path)
        try:
            displayed_manifest = manifest.relative_to(project.root)
        except ValueError:
            displayed_manifest = manifest
        if args.json and result_record.get("schema") == "agentfem.simulation-result":
            from ._result_menu import result_summary
            record = {**record, "result_summary": result_summary(result_record, manifest)}
        elif not args.json:
            human = presentation.format_result(result_record, manifest, display_path=displayed_manifest)
    gate = record.get("verification_gate") if args.require_verified or args.require_claim else None
    if gate and not gate["passed"]:
        human += (f"\n{gate['code']}: verified or validated result required; "
                  f"result={gate['result_status']}; integrity={gate['integrity']}; "
                  f"trust={gate['trust_level']}; unresolved={gate['unresolved']}; "
                  f"missing claims={gate['missing_claims']}; duplicates={gate['duplicate_claims']}")
    _emit(
        record,
        as_json=args.json,
        human=human,
    )
    if status == "failed":
        return 1
    return 3 if gate and not gate["passed"] else 0


def _command_inspect(args) -> int:
    record, selected = _load_record(args.path, args.project)
    probing = any(getattr(args, name, None) is not None for name in ("node", "cell", "frame", "field"))
    if getattr(args, "history", None) is not None or getattr(args, "plot", None) is not None:
        if not args.history or probing or args.evidence:
            raise ValueError("Choose --history NAME with an optional --plot output.png separately.")
        from ._review_evidence import read_curve
        curve = read_curve(selected, args.history, args.plot)
        _emit(curve, as_json=args.json, human=(
            f"{curve['name']} [{curve['unit'] or 'unit not recorded'}] | "
            f"{curve['sample_count']} samples over {curve['abscissa_name']} "
            f"{curve['abscissa_range']} {curve['abscissa_unit'] or ''}"))
        return 0
    if probing:
        from .results.inspection import probe_visualization
        if args.evidence or not args.field or record.get("schema") != "agentfem.simulation-result":
            raise ValueError("Select one saved result, --field and --node or --cell, without --evidence.")
        probe = probe_visualization(selected, field=args.field, node=args.node, cell=args.cell,
                                    frame=-1 if args.frame is None else args.frame)
        _emit(probe, as_json=args.json, human=(
            f"Frame {probe['frame']} | {probe['association']} {probe['index']} | "
            f"{probe['field']} = {probe['value']} {probe['unit'] or '(unit not recorded)'}"))
        return 0
    if getattr(args, "evidence", False):
        from ._review_evidence import result_evidence, format_evidence
        evidence = result_evidence(record, selected)
        _emit(evidence, as_json=args.json, human=format_evidence(evidence))
        return 0
    if getattr(args, "quantity", None):
        from ._result_menu import result_summary
        if record.get("schema") != "agentfem.simulation-result":
            raise ValueError(f"AFM-RECORD-RESULT: no result values at {selected} "
                             f"(status: {record.get('status', 'unknown')}).")
        brief = result_summary(record, selected, names=args.quantity)
        human = "\n".join(f"{item['name']}: {item['value']} {item['unit'] or ''}".rstrip()
                          for item in brief["key_quantities"]) if not args.json else None
        _emit(brief, as_json=args.json, human=human)
        return 0
    if getattr(args, "files", False):
        from ._result_menu import result_files
        files = result_files(record, selected)
        record = {"schema": "agentfem.result-files", "schema_version": "0.1.0", "record": str(selected), "files": files}
        human = "Result files (keep XDMF and its HDF5 companions together):\n" + (
            "\n".join(f"  {'OK' if f['exists'] else 'MISSING'}  {f['path']}" for f in files)
            or "  No artifacts recorded. Use agentfem show for execution status.")
        _emit(record, as_json=args.json, human=human)
        return 2 if any(not f["exists"] for f in files) else 0
    if args.json and getattr(args, "summary", False) and record.get("schema") in (
            RUN_SCHEMA, "agentfem.latest-run"):
        from ._project_records import execution_summary
        _emit(execution_summary(record, selected), as_json=True)
        return 0
    if record.get("schema") == "agentfem.simulation-result":
        from ._result_menu import result_menu, result_summary
        if args.json and getattr(args, "summary", False):
            _emit(result_summary(record, selected), as_json=True)
            return 0
        record = {**record, "result_menu": result_menu(record, selected)}
    _emit(record, as_json=args.json, human=presentation.format_record(record, selected))
    return 0


def _command_compare(args) -> int:
    reference, left = _load_record(args.reference, args.project)
    candidate, right = _load_record(args.candidate, args.project)
    if args.settings:
        if args.quantity or args.history or args.rtol or args.station or args.sampling or args.csv:
            raise ValueError('--settings compares declarations; do not combine it with observable or tolerance options.')
        from .provenance import compare_model_settings
        def settings(record):
            if record.get('schema') == 'agentfem.model-settings.v1':
                return record
            metadata = record.get('metadata')
            return metadata.get('model_settings') if isinstance(metadata, dict) else None
        record = compare_model_settings(settings(reference), settings(candidate))
        lines = [f"Model settings comparison: {record['status']}"]
        for category in ('scientific_changes', 'operational_changes', 'source_changes', 'software_changes'):
            lines.extend(f"  {category}: {item['path']} | {item['expected']} -> {item['actual']}" for item in record[category])
        lines.append('Registered settings only; incomplete coverage is inconclusive.')
        _emit(record, as_json=args.json, human='\n'.join(lines))
        return 0 if record['status'] == 'unchanged_within_recorded_scope' else 2
    from .results.comparison import compare_records
    if args.history:
        from .results.history_archive import read_histories

        # File access is explicit here, never hidden inside compare_records.
        # Enriched records are ephemeral; do not rewrite their sealed manifests.
        if reference.get("history_archive") is not None:
            reference = {**reference, "history_records": [h.as_dict() for h in read_histories(left)]}
        if candidate.get("history_archive") is not None:
            candidate = {**candidate, "history_records": [h.as_dict() for h in read_histories(right)]}
    record = compare_records(reference, candidate, quantities=args.quantity,
                             histories=args.history, atol=args.atol, rtol=args.rtol,
                             stations=args.station, sampling=args.sampling, include_samples=args.csv is not None)
    record.update(reference=str(left), candidate=str(right))
    if args.csv and record["status"] != "incompatible":
        from .results.comparison import write_comparison_csv
        write_comparison_csv(record, args.csv)
        record["csv"] = str(args.csv.resolve())
        for check in record["checks"]:
            check.pop("samples")
    lines = [f"Result comparison: {record['status']}"]
    for check in record["checks"]:
        if "stations" in check:
            lines.append(f"  {check['sampling']} sampling at {check['stations']} {check['abscissa_unit']}")
        if "maximum_absolute_error" in check:
            relative = check["relative_l2_error"]
            relative_text = f"{relative:.6g}" if relative is not None else "unavailable (zero reference)"
            lines.append(f"  {check['name']}: {check['status']} | "
                         f"max abs: {check['maximum_absolute_error']:.6g} {check['unit']} | "
                         f"relative L2: {relative_text}")
        else:
            lines.append(f"  {check['name']}: {check['code']} — {check['message']}")
    lines.append("Selected observables only; this does not promote scientific trust or compare fields.")
    _emit(record, as_json=args.json, human="\n".join(lines))
    return 0 if record["status"] == "within_tolerance" else 2


def _command_runs(args) -> int:
    project = _project(args.project)
    records = []
    if project.output_directory.is_dir():
        paths = sorted(
            project.output_directory.rglob("execution.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in paths[: args.limit]:
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            record["directory_name"] = path.parent.name
            record["record"] = str(path)
            records.append(record)
    result = {
        "schema": "agentfem.run-index",
        "schema_version": "0.1.0",
        "project": project.name,
        "runs": records,
    }
    _emit(result, as_json=args.json, human=presentation.format_run_table(records))
    return 0


def _command_inspect_abaqus(args) -> int:
    from .mesh import inspect_abaqus_input

    report = inspect_abaqus_input(Path(args.path).expanduser().resolve())
    record = report.summary()
    if args.write:
        destination = Path(args.write).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(_json(record) + "\n", encoding="utf-8")
        record["written_report"] = str(destination)
    _emit(record, as_json=args.json, human=report.text())
    return 0


def _command_inspect_mesh(args) -> int:
    """Inventory external topology and expose reviewed compatibility."""

    from .mesh import inspect_external_mesh

    report = inspect_external_mesh(
        Path(args.path).expanduser().resolve(),
        input_format=args.input_format,
    )
    record = {
        "schema": "agentfem.external-mesh-inspection",
        "schema_version": "0.1.0",
        **report.as_dict(),
    }
    lines = [
        f"External mesh · {record['source_path']}",
        f"  points: {record['point_count']} · geometric dimension: {record['geometric_dimension']}",
        "  cell blocks:",
    ]
    for block in record["cell_blocks"]:
        compatibility = block["compatibility"]
        lines.append(
            f"    {block['cell_type']}: {block['count']} · "
            f"{compatibility['import_maturity']} · "
            f"{compatibility['topology'] or 'no solver topology'}"
        )
    if record["cell_sets"]:
        lines.append("  cell sets: " + ", ".join(record["cell_sets"]))
    if record["point_sets"]:
        lines.append("  point sets: " + ", ".join(record["point_sets"]))
    lines.append(
        "  quality: convert the selected solver domain, then run "
        "mesh.audit_quality(..., strict=True)"
    )
    _emit(record, as_json=args.json, human="\n".join(lines))
    return 0


def _command_inspect_user_material(args) -> int:
    from .constitutive.user_material import inspect_abaqus_user_material

    report = inspect_abaqus_user_material(
        Path(args.path).expanduser().resolve(), kind=args.kind
    )
    record = report.summary()
    if args.write:
        destination = Path(args.write).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(_json(record) + "\n", encoding="utf-8")
        record["written_report"] = str(destination)
    _emit(record, as_json=args.json, human=report.format())
    return 2 if report.status == "manual_adaptation_required" else 0


def _command_migrate_abaqus(args) -> int:
    from .mesh import create_abaqus_migration_project

    record = create_abaqus_migration_project(
        Path(args.source).expanduser().resolve(),
        Path(args.destination).expanduser().resolve(),
        name=args.name,
        created_with=__version__,
        user_material_sources=_named_paths(
            args.user_material,
            option="--user-material",
        ),
    )
    _emit(
        record,
        as_json=args.json,
        human=(
            f"Created reviewable Abaqus migration project: {record['project']}\n"
            f"  plan: {record['migration_plan']}\n"
            f"  review: {record['migration_report']}\n"
            f"  native lowering: {record['native_lowering_status']}\n"
            "Next: run `agentfem check`, then review migration.json."
        ),
    )
    return 0


def _command_lower_abaqus(args) -> int:
    from .mesh import lower_abaqus_migration_project

    record = lower_abaqus_migration_project(
        Path(args.project).expanduser().resolve(),
        reviewed_by=args.reviewed_by,
        unit_system=args.unit_system,
        activate=args.activate,
        force=args.force,
    )
    _emit(
        record,
        as_json=args.json,
        human=(
            f"Created reviewed native Abaqus draft: {record['entrypoint']}\n"
            f"  decision: {record['lowering_record']}\n"
            f"  status: {record['status']}\n"
            + (
                "Next: run `agentfem check` and `agentfem run`."
                if args.activate
                else "Review the draft, then rerun with --activate --force."
            )
        ),
    )
    return 0


def _command_verify(args) -> int:
    record, path = _load_record(args.path, args.project, require_result=True)
    report = provenance._verify_record(path.resolve(), record)
    if args.evidence:
        from ._review_evidence import result_evidence, format_evidence
        evidence = result_evidence(record, path, integrity=report.summary())
        _emit(evidence, as_json=args.json, human=report.format() + "\n" + format_evidence(evidence))
    else:
        _emit(report.summary(), as_json=args.json, human=report.format())
    return 0 if report.verified else 2


def _command_telemetry(args) -> int:
    from . import feedback as reliability

    current = reliability._ensure_privacy_state()
    if args.action == "route":
        if args.route is None:
            raise ValueError("Use `agentfem telemetry route auto|global|china`.")
        selected = reliability.configure(
            current.mode,
            route=args.route,
            consent_source=current.consent_source or "cli",
        )
        record = selected.summary()
        human = f"Reliability route preference: {selected.route}."
    elif args.action in {"on", "basic"}:
        selected = reliability.configure("basic", consent_source="cli")
        record = selected.summary()
        human = (
            "Anonymous reliability reporting is explicitly enabled. Models, meshes, parameters, "
            "source code, paths, and results are never included."
        )
    elif args.action == "off":
        selected = reliability.configure("off", consent_source="cli")
        record = selected.summary()
        human = "Anonymous reliability reporting is off."
    elif args.action == "flush":
        record = reliability.flush()
        human = f"Reliability delivery: {record['status']} ({record['sent']} sent)."
    elif args.action == "show-last":
        event = reliability.last_event()
        record = {
            "schema": "agentfem.reliability-preview",
            "schema_version": "0.1.0",
            "event": event,
        }
        human = _json(record) if event else "No queued reliability event."
    else:
        record = current.summary()
        human = (
            f"Anonymous reliability reporting: {record['mode']}\n"
            f"Explicit consent: {record['consent']['granted']}\n"
            f"Route preference: {record['route']}\n"
            f"Delivery available: {record['delivery_available']}\n"
            f"Queued reports: {record['queue_size']}"
        )
    _emit(record, as_json=args.json, human=human)
    return 0


def _command_diagnose(args) -> int:
    from . import feedback as reliability

    record = reliability.diagnose(args.path, project=args.project)
    _emit(record, as_json=args.json, human=reliability.format_diagnosis(record))
    # The diagnosis command succeeded even when the execution it inspected
    # failed; reserve a non-zero status for an unavailable/invalid record.
    return 0


def _command_assist(args) -> int:
    from . import feedback as reliability

    record = reliability.create_support_directory(
        args.path,
        project=args.project,
        destination=args.output,
        force=args.force,
    )
    _emit(
        record,
        as_json=args.json,
        human=(
            f"Created private AgentFEM support task: {record['directory']}\n"
            "Give that directory to Codex or another AI agent. Nothing was uploaded."
        ),
    )
    return 0


def _command_feedback(args) -> int:
    from . import feedback as reliability

    if args.github:
        record = reliability.submit_github_issue(args.path, project=args.project)
        human = (
            f"Existing AgentFEM issue: {record['issue']['url']}"
            if record["status"] == "existing_issue"
            else f"Created AgentFEM issue: {record['url']}"
        )
    else:
        record = reliability.create_feedback_archive(
            args.path,
            project=args.project,
            destination=args.output,
        )
        human = (
            f"Created sanitized feedback archive: {record['archive']}\n"
            "Nothing was uploaded. Review it before sharing."
        )
    _emit(record, as_json=args.json, human=human)
    return 0


def _command_support(args) -> int:
    from . import community

    action = None
    if args.star:
        action = community.star()
    if args.acknowledge:
        community.acknowledge(kind=args.acknowledge)
    record = community.status(
        version=__version__,
        after_upgrade=args.after_upgrade,
        check_github=args.check_github,
    )
    if action is not None:
        record["action"] = action
    _emit(record, as_json=args.json, human=community.format_status(record))
    return 0


class _CLIArgumentError(ValueError):
    pass


class _StructuredArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise _CLIArgumentError(message)


def _record_arguments(command, *, default=None):
    command.add_argument(
        "path", nargs="?", default=default,
        help="Run directory, result.json, execution.json, or latest (default).",
    )
    command.add_argument("--project", help="Project directory for latest.")
    command.add_argument("--json", action="store_true", help="Print a JSON record.")


def build_parser(*, structured_errors: bool = False) -> argparse.ArgumentParser:
    parser_type = _StructuredArgumentParser if structured_errors else argparse.ArgumentParser
    parser = parser_type(prog="agentfem", description=__doc__)
    parser.add_argument("--version", action="version", version=f"AgentFEM {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Report the numerical runtime and optional integrations.")
    doctor.add_argument("--json", action="store_true")
    doctor.add_argument("--gpu", action="store_true",
                        help="Probe optional FP64 CUDA solvers, J2, explicit dynamics and graph replay without enabling them.")

    workspace = sub.add_parser(
        "workspace",
        help="Inspect or protect the project directory used by installed AgentFEM.",
    )
    workspace.add_argument("--path")
    workspace.add_argument(
        "--protect",
        action="store_true",
        help="On WSL, migrate ~/AgentFEMProjects to durable Windows storage.",
    )
    workspace.add_argument("--json", action="store_true")

    init = sub.add_parser("init", help="Create an installed-use AgentFEM project.")
    init.add_argument("path", nargs="?", default=".")
    init.add_argument("--template", default="static-solid")
    init.add_argument("--name")
    init.add_argument("--force", action="store_true")
    init.add_argument("--json", action="store_true")

    templates = sub.add_parser("templates", help="List version-matched installed project templates.")
    templates.add_argument("--json", action="store_true")

    check = sub.add_parser("check", help="Check project structure and Python syntax without solving.")
    check.add_argument("--project")
    check.add_argument("--json", action="store_true")
    check.add_argument("--review", metavar="FILE", help="Check a saved model.review(check_quality=True) snapshot separately. Never executes the case.")
    check.add_argument("--require-runtime", action="append", default=[], metavar="FEATURE",
                       help="Require petsc, mumps, jit, dolfinx_mpc or forms:GROUP. Repeatable. Implies --runtime.")
    check.add_argument("--runtime", action="store_true", help="Also check the numerical runtime; never execute case.py.")

    check.add_argument("--writable", action="store_true",
                       help="Create required directories and test temporary-file writes; never execute the model.")
    check.add_argument("--local-runtime", action="store_true",
                       help="Keep managed caches and runtime records inside the project.")

    upgrade = sub.add_parser(
        "upgrade",
        help="Inspect legacy patterns and produce a safe, agent-readable migration plan.",
    )
    upgrade.add_argument("--project")
    upgrade.add_argument("--apply-safe", action="store_true")
    upgrade.add_argument("--write-plan")
    upgrade.add_argument("--json", action="store_true")

    run = sub.add_parser("run", help="Run a project with a standard output and evidence contract.")
    run.add_argument("--project")
    run.add_argument("--supervise", action="store_true", help="Record actual child-process exit outside the numerical runtime.")
    run.add_argument("--timeout", type=_positive_finite_float, help="Wall-clock limit in seconds; requires --supervise.")
    run.add_argument("--local-runtime", action="store_true",
                     help="Use project-local caches and runtime records.")
    run.add_argument("--trace-after", type=_positive_finite_float,
                     help="Dump repeated Python stack traces after this many seconds, including shutdown; does not stop the solve.")
    run.add_argument("--run-id")
    run.add_argument("--require-verified", action="store_true",
                     help="Exit 3 unless a published result passes verification or validation.")
    run.add_argument("--require-claim", action="append", default=[], metavar="NAME",
                     help="Require a named scientific claim (repeatable; implies --require-verified).")
    run.add_argument("--name", help="Short human name for this run, such as baseline or fine-mesh.")
    run.add_argument("--output")
    run.add_argument("--mpi", type=_positive_int, default=1)
    run.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Show increment detail; repeat (-vv) to show nonlinear iterations.",
    )
    run.add_argument("--json", action="store_true")
    run.add_argument("--inside-mpi", action="store_true", help=argparse.SUPPRESS)
    run.add_argument(
        "case_arguments", nargs=argparse.REMAINDER, metavar="-- CASE_ARGUMENTS",
        help="Arguments passed unchanged to the project entrypoint after --.",
    )

    from ._remote_cli import configure
    configure(sub)

    mpi_run = sub.add_parser(
        "mpi-run",
        help="Run a command with an MPI launcher verified against the active environment.",
    )
    from ._cli_entry import configure_mpi_parser

    configure_mpi_parser(mpi_run)

    inspect = sub.add_parser("inspect", help="Summarize a result, execution, or latest-run record.")
    _record_arguments(inspect)
    location = inspect.add_mutually_exclusive_group()
    location.add_argument("--node", type=int, help="Zero-based saved display node index.")
    location.add_argument("--cell", type=int, help="Zero-based saved display cell index.")
    inspect.add_argument("--field", help="Exact saved field name.")
    inspect.add_argument("--frame", type=int, help="Saved frame index, default last.")
    inspect.add_argument("--history", help="Read a published path or time history by exact name.")
    inspect.add_argument("--plot", type=Path, help="Plot the selected history in a new PNG file.")
    inspect.add_argument("--evidence", action="store_true", help="List recorded balance, convergence and verification evidence.")

    show = sub.add_parser("show", help="Show a concise result summary; defaults to the latest run.")
    _record_arguments(show, default="latest")
    detail = show.add_mutually_exclusive_group()
    detail.add_argument("--files", action="store_true", help="List resolved artifact paths and missing files without opening applications.")
    detail.add_argument("--summary", action="store_true", help="With --json, return key values and file status without field or history arrays.")
    detail.add_argument("--quantity", action="append", metavar="NAME", help="Read a named result with its unit. Repeat for more values.")

    compare = sub.add_parser("compare", help="Compare selected result quantities or histories, without modifying results.")
    compare.add_argument("reference")
    compare.add_argument("candidate")
    compare.add_argument("--project")
    compare.add_argument("--quantity", action="append", default=[])
    compare.add_argument("--history", action="append", default=[])
    compare.add_argument("--csv", type=Path, help="Write aligned values and absolute errors to a new CSV file.")
    compare.add_argument("--station", action="append", type=float, help="Common history coordinate. Repeat in increasing order.")
    compare.add_argument("--sampling", choices=("exact", "linear"), help="Explicit history sampling rule. Requires --station.")
    comparison_mode = compare.add_mutually_exclusive_group(required=True)
    comparison_mode.add_argument("--settings", action="store_true", help="Compare frozen model settings separately from source and operational changes.")
    comparison_mode.add_argument("--atol", type=float, help="Absolute tolerance in each selected observable's declared unit.")
    compare.add_argument("--rtol", type=float, default=0.0)
    compare.add_argument("--json", action="store_true")

    runs = sub.add_parser("runs", help="List recent runs for the current project.")
    runs.add_argument("--project")
    runs.add_argument("--limit", type=_positive_int, default=20)
    runs.add_argument("--json", action="store_true")

    inspect_abaqus = sub.add_parser(
        "inspect-abaqus",
        help="Inventory an Abaqus input deck before migration or conversion.",
    )
    inspect_abaqus.add_argument("path")
    inspect_abaqus.add_argument("--write")
    inspect_abaqus.add_argument("--json", action="store_true")

    inspect_mesh = sub.add_parser(
        "inspect-mesh",
        help="Inventory external mesh blocks and AgentFEM compatibility before conversion.",
    )
    inspect_mesh.add_argument("path")
    inspect_mesh.add_argument(
        "--input-format",
        help="Explicit meshio reader name when a file extension is ambiguous.",
    )
    inspect_mesh.add_argument("--json", action="store_true")

    inspect_user_material = sub.add_parser(
        "inspect-user-material",
        help="Classify an Abaqus UMAT/UHYPER/VUMAT source without executing it.",
    )
    inspect_user_material.add_argument("path")
    inspect_user_material.add_argument(
        "--kind", choices=("auto", "UMAT", "UHYPER", "VUMAT"), default="auto"
    )
    inspect_user_material.add_argument("--write")
    inspect_user_material.add_argument("--json", action="store_true")

    migrate_abaqus = sub.add_parser(
        "migrate-abaqus",
        help="Create a fail-closed AgentFEM project from an Abaqus input deck.",
    )
    migrate_abaqus.add_argument("source")
    migrate_abaqus.add_argument("destination")
    migrate_abaqus.add_argument("--name")
    migrate_abaqus.add_argument(
        "--user-material",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Associate a deck *USER MATERIAL name with a UMAT/UHYPER source; "
            "repeat for multiple materials. Sources are inspected and bundled, "
            "never activated automatically."
        ),
    )
    migrate_abaqus.add_argument("--json", action="store_true")

    lower_abaqus = sub.add_parser(
        "lower-abaqus",
        help="Create a reviewed native draft from an eligible Abaqus migration.",
    )
    lower_abaqus.add_argument("project")
    lower_abaqus.add_argument("--reviewed-by", required=True)
    lower_abaqus.add_argument("--unit-system", required=True)
    lower_abaqus.add_argument("--activate", action="store_true")
    lower_abaqus.add_argument("--force", action="store_true")
    lower_abaqus.add_argument("--json", action="store_true")

    verify = sub.add_parser(
        "verify",
        help="Check a result manifest and the integrity of its registered artifacts.",
        description="Check result integrity, not engineering accuracy. A published result is required.",
        epilog="Example: agentfem verify outputs/001-run/result.json --json",
    )
    _record_arguments(verify)
    verify.add_argument("--evidence", action="store_true", help="Also list numerical evidence. Exit status still measures file integrity only.")

    capabilities = sub.add_parser(
        "capabilities",
        help="Inspect capabilities; --json keeps the full contract unless a topic is selected.",
    )
    capability_selection = capabilities.add_mutually_exclusive_group()
    capability_selection.add_argument(
        "topic",
        nargs="?",
        help="materials, meshes, procedures, workflow, runtime, extensions, or a material name",
    )
    capability_selection.add_argument("--api", help="Inspect a public MODULE.CALLABLE (function or exported class) or models.Model.METHOD.")
    capability_selection.add_argument("--task", help="Find an installed bilingual task recipe; task:ID selects an exact task.")
    capabilities.add_argument("--json", action="store_true")
    extension_command = sub.add_parser(
        "extensions",
        help="List installed extensions or explicitly activate selected packages.",
    )
    extension_command.add_argument("--load", action="append", default=[])
    extension_command.add_argument("--json", action="store_true")

    telemetry = sub.add_parser(
        "telemetry",
        help="Inspect or control privacy-bounded anonymous reliability reports.",
    )
    telemetry.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=("status", "basic", "on", "off", "route", "show-last", "flush"),
        help="Telemetry is off by default; 'basic' and the compatible 'on' alias explicitly opt in.",
    )
    telemetry.add_argument(
        "route",
        nargs="?",
        choices=("auto", "global", "china"),
        help="Preferred reliability route when action is 'route'.",
    )
    telemetry.add_argument("--json", action="store_true")

    diagnose = sub.add_parser(
        "diagnose",
        help="Explain the latest failed run locally without uploading evidence.",
    )
    diagnose.add_argument("path", nargs="?")
    diagnose.add_argument("--project")
    diagnose.add_argument("--json", action="store_true")

    assist = sub.add_parser(
        "assist",
        help="Create a private sanitized task for Codex or another AI agent.",
    )
    assist.add_argument("path", nargs="?")
    assist.add_argument("--project")
    assist.add_argument("--output")
    assist.add_argument("--force", action="store_true")
    assist.add_argument("--json", action="store_true")

    feedback_command = sub.add_parser(
        "feedback",
        help="Create a sanitized support archive or explicitly submit a GitHub issue.",
    )
    feedback_command.add_argument("path", nargs="?")
    feedback_command.add_argument("--project")
    feedback_command.add_argument("--output")
    feedback_command.add_argument("--github", action="store_true")
    feedback_command.add_argument("--json", action="store_true")

    support = sub.add_parser(
        "support",
        help="Show consent-first ways to support the AgentFEM community.",
    )
    support.add_argument("--after-upgrade", action="store_true")
    support.add_argument(
        "--check-github",
        action="store_true",
        help="Explicitly use an existing GitHub CLI login to check Star status.",
    )
    support.add_argument(
        "--star",
        action="store_true",
        help="Explicitly Star AgentFEM using an existing GitHub CLI login.",
    )
    support.add_argument(
        "--acknowledge",
        choices=("github_star", "supported_elsewhere"),
        help="Remember support locally without storing an account identity.",
    )
    support.add_argument("--json", action="store_true")
    return parser


def _dispatch(argv: list[str] | None = None, *, parsed=None) -> int:
    args = build_parser().parse_args(argv) if parsed is None else parsed
    try:
        if args.command == "remote":
            from ._remote_cli import execute
            return execute(args, _emit)
        if args.command == "doctor":
            from . import community

            report = platforms.runtime_report(probe_gpu=args.gpu)
            record = report.summary()
            support = community.status(
                version=__version__,
                after_upgrade=report.solver_ready,
            )
            record["community_support"] = support
            human = report.format()
            if support["invitation_due"]:
                human = f"{human}\n\n{community.format_status(support)}"
            _emit(record, as_json=args.json, human=human)
            return 0 if report.solver_ready else 2
        if args.command == "workspace":
            return _command_workspace(args)
        if args.command == "templates":
            root = resources.files(TEMPLATE_PACKAGE)
            descriptions = {}
            for name in _templates():
                if not isinstance(name, str) or not name:
                    raise ValueError("Expected a nonempty template name.")
                source = (root / name / "case.py").read_text(encoding="utf-8")
                descriptions[name] = (ast.get_docstring(ast.parse(source)) or "").partition("\n")[0]
            record = {"schema": "agentfem.templates", "schema_version": "0.1.0",
                      "templates": tuple(descriptions), "descriptions": descriptions}
            lines = (f"  - {name}: {title}" for name, title in descriptions.items())
            _emit(record, as_json=args.json, human="Available templates:\n" + "\n".join(lines))
            return 0
        if args.command == "init":
            target = Path(args.path).expanduser().resolve()
            name = args.name or target.name
            if args.name is None and not any(char.isascii() and char.isalnum() for char in name):
                name = "agentfem-project"
            _copy_template(args.template, target, name, force=args.force)
            project = ProjectConfig.load(target / PROJECT_FILENAME)
            record = {"schema": "agentfem.project-created", "schema_version": "0.1.0", "template": args.template, "project": project.summary()}
            _emit(record, as_json=args.json, human=f"Created AgentFEM project: {target}\nNext: cd {target} && agentfem check && agentfem run")
            return 0
        if args.command == "check":
            record = _check_project(_project(args.project), runtime=args.runtime, writable=args.writable,
                                    requirements=args.require_runtime)
            if args.review:
                from ._review_evidence import check_saved_review
                review = check_saved_review(args.review)
                record["saved_review"] = review
                if review["unchecked"]:
                    record["warnings"] += ("Not checked in snapshot: " + ", ".join(review["unchecked"]),)
                record["errors"].extend(review["errors"])
                if record["errors"]:
                    record["status"] = "failed"
            _emit(record, as_json=args.json, human=_format_check(record))
            return 0 if record["status"] == "passed" else 2
        if args.command == "upgrade":
            return _command_upgrade(args)
        if args.command == "run":
            if args.mpi <= 0:
                raise ValueError("--mpi must be positive")
            return _command_run(args)
        if args.command == "mpi-run":
            if args.ranks <= 0:
                raise ValueError("--ranks must be positive")
            return _command_mpi_run(args)
        if args.command == "inspect":
            return _command_inspect(args)
        if args.command == "show":
            return _command_inspect(args)
        if args.command == "compare":
            return _command_compare(args)
        if args.command == "runs":
            if args.limit <= 0:
                raise ValueError("--limit must be positive")
            return _command_runs(args)
        if args.command == "inspect-abaqus":
            return _command_inspect_abaqus(args)
        if args.command == "inspect-mesh":
            return _command_inspect_mesh(args)
        if args.command == "inspect-user-material":
            return _command_inspect_user_material(args)
        if args.command == "migrate-abaqus":
            return _command_migrate_abaqus(args)
        if args.command == "lower-abaqus":
            return _command_lower_abaqus(args)
        if args.command == "verify":
            return _command_verify(args)
        if args.command == "telemetry":
            return _command_telemetry(args)
        if args.command == "diagnose":
            return _command_diagnose(args)
        if args.command == "assist":
            return _command_assist(args)
        if args.command == "feedback":
            return _command_feedback(args)
        if args.command == "support":
            return _command_support(args)
        if args.command == "extensions":
            extensions.load_extensions(args.load)
            record = extensions.extension_status()
            installed = record["installed"]
            human = "Installed AgentFEM extensions:\n" + (
                "\n".join(
                    f"  - {item['name']} "
                    f"({item['distribution'] or 'unknown package'})"
                    for item in installed
                )
                if installed
                else "  <none>"
            )
            _emit(record, as_json=args.json, human=human)
            return 0
        if args.command == "capabilities":
            if args.task is not None:
                from ._task_discovery import task_record, format_task
                record = task_record(args.task)
                _emit(record, as_json=args.json, human=format_task(record))
                return 0
            if args.api is not None:
                from ._api_discovery import callable_record, format_callable

                record = callable_record(args.api)
                _emit(record, as_json=args.json, human=format_callable(record))
                return 0
            from ._capability_discovery import build_capability_record

            record = build_capability_record(args.topic, templates=_templates)
            _emit(
                presentation.capability_record(record, args.topic) if args.json else record,
                as_json=args.json,
                human=None if args.json else presentation.format_capabilities(record, args.topic),
            )
            return 2 if record.get("unavailable_sections") else 0
    except (OSError, FileExistsError, ValueError, RuntimeError, ImportError) as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        details = getattr(exc, "details", None)
        if callable(details):
            error["details"] = details()
        _emit(
            {
                "schema": "agentfem.cli-error",
                "schema_version": "0.1.0",
                "status": "failed",
                "error": error,
            },
            as_json=getattr(args, "json", False),
            human=f"AgentFEM: {exc}",
        )
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the product shell with optional consent-gated reliability reporting."""

    from . import feedback as reliability

    selected_argv = list(sys.argv[1:] if argv is None else argv)
    # Case arguments after -- belong to the user's program, not this shell.
    shell_arguments = selected_argv[:selected_argv.index("--")] if "--" in selected_argv else selected_argv
    try:
        parser = build_parser(structured_errors="--json" in shell_arguments)
        if shell_arguments[:2] == ["remote", "run"]:
            # Positional target and ID must not swallow CLI options after them.
            parsed = parser.parse_args(shell_arguments)
            parsed.case_arguments = selected_argv[len(shell_arguments) + 1:]
        else:
            parsed = parser.parse_args(selected_argv)
    except _CLIArgumentError as exc:
        # Argument diagnostics must work before any MPI/runtime initialization.
        print(_json({
            "schema": "agentfem.cli-error",
            "schema_version": "0.1.0",
            "status": "failed",
            "stage": "argument_parsing",
            "error": {"type": "ArgumentError", "code": "AFM-CLI-ARGUMENT", "message": str(exc)},
        }), flush=True)
        return 2
    if getattr(parsed, "supervise", False):
        from ._run_supervisor import supervise
        try:
            return supervise(parsed, selected_argv)
        except (OSError, ValueError, RuntimeError) as error:
            print(_json({"schema": "agentfem.cli-error", "status": "failed",
                         "error": {"code": "AFM-SUPERVISE", "message": str(error)}}), flush=True)
            return 2
    if parsed.command == "run" and getattr(parsed, "timeout", None) is not None:
        print(_json({"schema": "agentfem.cli-error", "status": "failed",
                     "error": {"code": "AFM-SUPERVISE-REQUIRED", "message": "--timeout requires --supervise"}}), flush=True)
        return 2
    from ._project_runtime import local_runtime
    try:
        root = _project(parsed.project).root if getattr(parsed, "local_runtime", False) else None
        with local_runtime(root):
            return _execute_cli(parsed, reliability)
    except (OSError, ValueError, RuntimeError) as error:
        record = {"schema": "agentfem.cli-error", "schema_version": "0.1.0", "status": "failed",
                  "error": {"code": "AFM-RUNTIME-SETUP", "type": type(error).__name__,
                            "message": str(error)}}
        _emit(record, as_json=bool(getattr(parsed, "json", False)), human=str(error))
        return 2


def _optional_observation(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as error:
        print(f"AgentFEM optional runtime record unavailable: {type(error).__name__}",
              file=sys.stderr, flush=True)
        return None


def _execute_cli(parsed, reliability):
    as_json = bool(getattr(parsed, "json", False))
    if getattr(parsed, "trace_after", None) is not None:
        import faulthandler
        import atexit
        # Keep the watchdog through interpreter shutdown; cancellation here
        # would miss MPI finalization and non-daemon thread joins.
        faulthandler.dump_traceback_later(parsed.trace_after, repeat=True)
        atexit.register(faulthandler.cancel_dump_traceback_later)
    # Explicit prerequisite checks must stay local, even after telemetry opt-in.
    if parsed.command == "check" and parsed.require_runtime:
        return _dispatch(parsed=parsed)
    if parsed.command not in {
        "telemetry",
        "diagnose",
        "assist",
        "feedback",
        "support",
    }:
        _optional_observation(reliability.show_notice_once, as_json=as_json)
    started = time.monotonic()
    exit_code = _dispatch(parsed=parsed)
    # ``agentfem run --mpi N`` is a launcher. The rank-zero child records the
    # actual solve, preventing one user action from producing two events.
    launcher_only = (
        parsed.command == "run"
        and getattr(parsed, "mpi", 1) > 1
        and not getattr(parsed, "inside_mpi", False)
    )
    if not launcher_only:
        observation = _optional_observation(reliability.observe_cli,
            parsed.command,
            exit_code,
            duration_seconds=time.monotonic() - started,
            project=getattr(parsed, "project", None),
        )
        escalation = observation.get("escalation") if observation else None
        if (
            not as_json
            and isinstance(escalation, dict)
            and escalation.get("suggest_agent_now")
        ):
            print(
                "This failure has repeated three times. Create a private task for "
                "Codex with: agentfem assist --force",
                file=sys.stderr,
                flush=True,
            )
    return exit_code


if __name__ == "__main__":
    from ._cli_entry import main as entry_main
    raise SystemExit(entry_main())
