from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT / "src" / "agentfem"
API_CONTRACT = PACKAGE_DIR / "_api_contract.py"
DOCS_DIR = ROOT / "docs"
SITE_DIR = ROOT / "site"
API_REFERENCE = DOCS_DIR / "reference" / "api.md"
AGENT_MANIFEST = DOCS_DIR / "agentfem.json"
LLMS_ENTRY = DOCS_DIR / "llms.txt"
LOGO_SOURCE = ROOT / "logo" / "AgentFEM_logo_transparent.png"
LOGO_TARGET = DOCS_DIR / "assets" / "images" / LOGO_SOURCE.name
PUBLIC_API_LEVELS = {
    "core": "CORE_WORKFLOW_MODULES",
    "advanced": "ADVANCED_WORKFLOW_MODULES",
    "expert": "EXPERT_WORKFLOW_MODULES",
}
PUBLIC_MODEL_API_LEVELS = {
    "core": "CORE_MODEL_API",
    "advanced": "ADVANCED_MODEL_API",
    "compatibility": "COMPATIBILITY_MODEL_API",
}
TESTED_PYTHON = "3.11"
TESTED_DOLFINX = "0.11"
CONDAFORGE_INSTALL = (
    "mamba create -n agentfem-env --override-channels -c conda-forge "
    f"python={TESTED_PYTHON} fenics-dolfinx={TESTED_DOLFINX} c-compiler cxx-compiler "
    "scipy matplotlib-base gmsh python-gmsh agentfem"
)
TUNA_INSTALL = (
    "env -u CONDARC -u MAMBARC -u MAMBA_JSON mamba create -n agentfem-env --no-rc --override-channels "
    "-c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge "
    f"python={TESTED_PYTHON} fenics-dolfinx={TESTED_DOLFINX} c-compiler cxx-compiler "
    "scipy matplotlib-base gmsh python-gmsh agentfem"
)


def onboarding_contract() -> dict[str, object]:
    """Agent guidance, not an installer executable or a permission grant."""
    return {
        "schema_version": 2,
        "mode": "agent-assisted",
        "requires_repository_checkout": False,
        "detect": {
            "platform": "On Windows x64 start with installation.windows_native_candidate. Use WSL2 for a requested Linux environment or distributed PETSc work. Reuse a compatible existing environment.",
            "environment": "Before downloading AgentFEM, reuse a compatible FEniCSx environment if available; otherwise install AgentFEM and FEniCSx together using the selected conda channel.",
            "channel": "Use the user's requested or recorded mirror choice; no mirror means ask before switching if conda-forge fails. Do not infer location from IP, language or VPN.",
            "unknown": "Ask only for the missing choice; do not guess installed platform state from a blocked probe.",
        },
        "routes": {
            "windows-native": {
                "guide": "windows_agent_installation/#native-windows-conda",
                "progress": "windows_milestones",
                "contract": "installation.windows_native_candidate",
                "sequence": ["inspect", "manager", "environment", "readiness"],
            },
            "windows-wsl2": {
                "guide": "windows_agent_installation/#wsl2-installation",
                "progress": "wsl_milestones",
                "sequence": ["inspect", "wsl_platform", "ubuntu", "ordinary_user", "environment", "readiness"],
                "platform_only_command": "wsl --install --no-distribution --web-download",
                "platform_command_requires": "Missing platform, approved elevation, supported WSL options; not for healthy existing WSL.",
                "mirror_distribution": "Verified TUNA Ubuntu image import; do not depend on GitHub distribution metadata.",
                "existing_environment": "Reuse; no automatic overwrite, unregister, conversion or package upgrade.",
            },
            "linux": {"guide": "getting_started/", "sequence": ["inspect", "environment", "readiness"]},
            "macos": {"guide": "getting_started/", "sequence": ["inspect", "environment", "readiness"]},
        },
        "failure_policy": {
            "automatic_attempts_per_stage": 1,
            "attempt_scope": "One attempt per unchanged command/environment plan; a diagnosed correction can produce a new plan.",
            "on_failure": "Retain the exact error and exit code; diagnose and correct permitted local causes autonomously. Request user action only for a real permission, restart or private-account step.",
            "retry_requires": "A justified changed plan or readiness; never repeat a blocked command unchanged or bypass security policy.",
            "no_policy_bypass": True,
            "no_global_security_or_proxy_changes": True,
        },
        "handoffs": {
            "permission": "Approve this specific operation in your agent, or run the displayed command in your own terminal.",
            "elevation": "Open Terminal (Administrator), run the displayed platform command, and restart only if requested.",
            "restart": "Save your work and restart. Continue from the installed state; do not reinstall.",
            "download": "Diagnose the source and use a verified permitted alternative when available. If a user download is actually required, show one verified download/import step; do not repeat the failed download unchanged.",
            "account": "Agent prepares an ordinary account for an authorised new import; reuse existing users, no shared password. Enter Store/bundle credentials privately if prompted.",
            "kernel": "Distinguish legacy missing kernel from modern WSL update. If automatic download fails, give one verified architecture-matched Microsoft link, filename and double-click action; check readiness afterward.",
        },
        "progress": {
            "format": "stage: status — next action",
            "max_user_actions_at_once": 1,
            "windows_milestones": ["1/3 Package manager", "2/3 AgentFEM", "3/3 Readiness"],
            "wsl_milestones": ["1/3 WSL", "2/3 Ubuntu and account", "3/3 AgentFEM"],
            "manual_commands": "Only the current short block in the correct shell; separate download, verification and import. Keep integrity checks; check success before continuing.",
            "agent_execution": "Perform permitted commands directly; report completed stage, next stage and whether user action is needed. No invented percentages or duration promises.",
        },
        "remember": ["selected_channel", "distribution", "ordinary_user", "environment_path", "installed_version", "last_successful_stage"],
        "never_record": ["passwords", "tokens"],
        "completion": {
            "checks": ["installed_identity", "doctor", "workspace_protection_on_wsl"],
            "identity": "The doctor process must report the selected interpreter and imported package/distribution, matching runtime version and process exit. Verify precompiled forms on native Windows and the MPI launcher on PETSc routes.",
            "summary": ["installed_version", "environment", "readiness"],
            "not_sufficient": ["download_finished", "platform_ready", "import_success"],
            "stop_after_readiness": True,
            "simulation_required": False,
        },
        "optional_next_step": {
            "offer": "Would you like to try a small example, or work on your own model?",
            "requires_user_request": True,
            "example_sequence": ["init", "check", "run", "show", "verify"],
            "existing_request_is_sufficient": True,
            "no_automatic_follow_on_tasks": True,
        },
    }


@dataclass(frozen=True)
class ApiObject:
    kind: str
    name: str
    signature: str
    summary: str


def project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise RuntimeError("Could not determine AgentFEM version from pyproject.toml")
    return match.group(1)


def public_api_levels() -> dict[str, tuple[str, ...]]:
    """Read progressive API declarations without importing the FEM runtime."""

    tree = ast.parse(API_CONTRACT.read_text())
    assignments = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else (node.target,))
        if isinstance(target, ast.Name)
    }
    levels = {}
    for level, name in PUBLIC_API_LEVELS.items():
        try:
            value = ast.literal_eval(assignments[name])
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"{name} must be a literal tuple in __init__.py"
            ) from exc
        if not isinstance(value, tuple) or any(
            not isinstance(item, str) or not item for item in value
        ):
            raise RuntimeError(f"{name} must contain non-empty module names.")
        levels[level] = value
    return levels


def public_modules() -> tuple[str, ...]:
    """Return the stable complete inventory in disclosure order."""

    return tuple(
        dict.fromkeys(
            module for modules in public_api_levels().values() for module in modules
        )
    )


def public_model_api_levels() -> dict[str, tuple[str, ...]]:
    """Read the Model facade vocabulary without importing FEniCSx."""

    tree = ast.parse(API_CONTRACT.read_text())
    assignments = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else (node.target,))
        if isinstance(target, ast.Name)
    }
    levels = {}
    for level, name in PUBLIC_MODEL_API_LEVELS.items():
        try:
            value = ast.literal_eval(assignments[name])
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(f"{name} must be a literal tuple in models.py") from exc
        if not isinstance(value, tuple) or any(
            not isinstance(item, str) or not item for item in value
        ):
            raise RuntimeError(f"{name} must contain non-empty method names.")
        levels[level] = value
    return levels


def _annotation(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except (AttributeError, ValueError):
        return ""


def _signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef, *, drop_first: bool = False
) -> str:
    args: list[str] = []
    positional = [*node.args.posonlyargs, *node.args.args]
    defaults = [None] * (len(positional) - len(node.args.defaults)) + list(
        node.args.defaults
    )
    if drop_first and positional and positional[0].arg in {"self", "cls"}:
        positional = positional[1:]
        defaults = defaults[1:]
    for index, (argument, default) in enumerate(zip(positional, defaults)):
        if node.args.posonlyargs and index == len(node.args.posonlyargs):
            args.append("/")
        item = argument.arg
        annotation = _annotation(argument.annotation)
        if annotation:
            item += f": {annotation}"
        if default is not None:
            item += f" = {ast.unparse(default)}"
        args.append(item)
    if node.args.vararg is not None:
        item = f"*{node.args.vararg.arg}"
        annotation = _annotation(node.args.vararg.annotation)
        if annotation:
            item += f": {annotation}"
        args.append(item)
    elif node.args.kwonlyargs:
        args.append("*")
    for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
        item = argument.arg
        annotation = _annotation(argument.annotation)
        if annotation:
            item += f": {annotation}"
        if default is not None:
            item += f" = {ast.unparse(default)}"
        args.append(item)
    if node.args.kwarg is not None:
        item = f"**{node.args.kwarg.arg}"
        annotation = _annotation(node.args.kwarg.annotation)
        if annotation:
            item += f": {annotation}"
        args.append(item)
    returns = _annotation(node.returns)
    suffix = f" -> {returns}" if returns else ""
    return f"{node.name}({', '.join(args)}){suffix}"


def _summary(node: ast.AST) -> str:
    doc = ast.get_docstring(node, clean=True) or ""
    return doc.split("\n\n", maxsplit=1)[0].replace("\n", " ").strip()


def _module_path(module: str) -> Path | None:
    file_path = PACKAGE_DIR / f"{module}.py"
    if file_path.exists():
        return file_path
    package_path = PACKAGE_DIR / module / "__init__.py"
    return package_path if package_path.exists() else None


def _public_definitions(tree: ast.Module) -> dict[str, ast.AST]:
    """Resolve definitions and simple compatibility aliases without imports."""

    definitions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    aliases = {
        target.id: node.value.id
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    unresolved = dict(aliases)
    while unresolved:
        progressed = False
        for public_name, source_name in tuple(unresolved.items()):
            if source_name in definitions:
                definitions[public_name] = definitions[source_name]
                unresolved.pop(public_name)
                progressed = True
        if not progressed:
            break
    return definitions


def module_api(module: str) -> tuple[ApiObject, ...]:
    path = _module_path(module)
    if path is None:
        return ()
    tree = ast.parse(path.read_text(), filename=str(path))
    objects: list[ApiObject] = []
    seen: set[str] = set()

    def append_node(node: ast.AST, *, public_name: str | None = None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                return
            name = public_name or node.name
            if name in seen:
                return
            signature = _signature(node)
            if name != node.name:
                signature = signature.replace(node.name, name, 1)
            objects.append(ApiObject("function", name, signature, _summary(node)))
            seen.add(name)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            name = public_name or node.name
            if name in seen:
                return
            init = next(
                (
                    item
                    for item in node.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name == "__init__"
                ),
                None,
            )
            signature = name
            if init is not None:
                signature = _signature(init, drop_first=True).replace(
                    "__init__", name, 1
                )
            objects.append(ApiObject("class", name, signature, _summary(node)))
            seen.add(name)

    for node in tree.body:
        append_node(node)

    documented_assignment = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_DOCUMENTED_REEXPORTS"
                for target in node.targets
            )
        ),
        None,
    )
    if documented_assignment is not None:
        try:
            documented_reexports = ast.literal_eval(documented_assignment.value)
        except (ValueError, TypeError) as exc:
            raise RuntimeError(
                f"_DOCUMENTED_REEXPORTS in {path} must be a literal mapping."
            ) from exc
        sources = {}
        for public_name, relative_module in documented_reexports.items():
            imported_path = path.parent.joinpath(
                *str(relative_module).split(".")
            ).with_suffix(".py")
            if not imported_path.exists():
                raise RuntimeError(
                    f"Documented API source {relative_module!r} does not exist "
                    f"beside {path}."
                )
            if imported_path not in sources:
                imported_tree = ast.parse(
                    imported_path.read_text(), filename=str(imported_path)
                )
                sources[imported_path] = _public_definitions(imported_tree)
            selected = sources[imported_path].get(public_name)
            if selected is None:
                raise RuntimeError(
                    f"Documented API object {public_name!r} was not found in "
                    f"{imported_path}."
                )
            append_node(selected, public_name=public_name)

    if path.name == "__init__.py":
        for statement in tree.body:
            if not isinstance(statement, ast.ImportFrom) or statement.level != 1:
                continue
            if statement.module is None:
                continue
            imported_path = path.parent.joinpath(*statement.module.split("."))
            if imported_path.with_suffix(".py").exists():
                imported_path = imported_path.with_suffix(".py")
            elif (imported_path / "__init__.py").exists():
                imported_path = imported_path / "__init__.py"
            else:
                continue
            imported_tree = ast.parse(
                imported_path.read_text(), filename=str(imported_path)
            )
            definitions = _public_definitions(imported_tree)
            for alias in statement.names:
                public_name = alias.asname or alias.name
                if public_name.startswith("_"):
                    continue
                selected = definitions.get(alias.name)
                if selected is not None:
                    append_node(selected, public_name=public_name)
        lazy_assignment = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "_LAZY_EXPORTS"
                    for target in node.targets
                )
            ),
            None,
        )
        if lazy_assignment is not None:
            try:
                lazy_exports = ast.literal_eval(lazy_assignment.value)
            except (ValueError, TypeError) as exc:
                raise RuntimeError(
                    f"_LAZY_EXPORTS in {path} must be a literal mapping."
                ) from exc
            for public_name, relative_module in lazy_exports.items():
                imported_path = path.parent.joinpath(
                    *str(relative_module).split(".")
                ).with_suffix(".py")
                if not imported_path.exists():
                    raise RuntimeError(
                        f"Lazy API source {relative_module!r} does not exist in {path.parent}."
                    )
                imported_tree = ast.parse(
                    imported_path.read_text(), filename=str(imported_path)
                )
                selected = next(
                    (
                        node
                        for node in imported_tree.body
                        if isinstance(
                            node,
                            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                        )
                        and node.name == public_name
                    ),
                    None,
                )
                if selected is None:
                    raise RuntimeError(
                        f"Lazy API object {public_name!r} was not found in {imported_path}."
                    )
                append_node(selected, public_name=public_name)
    return tuple(objects)


def render_api_reference() -> str:
    modules = public_modules()
    lines = [
        "---",
        "title: Python API",
        "description: Automatically generated public AgentFEM Python API index.",
        "hide:",
        "  - toc",
        "---",
        "",
        "# Python API",
        "",
        "This index is generated from the public workflow modules declared by",
        "AgentFEM. It is a discovery surface: detailed scientific meaning, maturity,",
        "and evidence remain in the linked guides and scientific function reference.",
        "",
        '!!! info "Generated reference"',
        "    Run `python build_docs.py` to refresh this page after public API changes.",
        "",
    ]
    for module in modules:
        objects = module_api(module)
        lines.extend((f"## `agentfem.{module}`", ""))
        if not objects:
            lines.extend(
                (
                    "This package exposes its public objects through focused submodules.",
                    "",
                )
            )
            continue
        lines.extend(("| Kind | Public object | Purpose |", "| --- | --- | --- |"))
        for item in objects:
            signature = item.signature.replace("|", "\\|")
            summary = item.summary.replace("|", "\\|") or "Public AgentFEM object."
            lines.append(f"| {item.kind} | `{signature}` | {summary} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_agent_manifest() -> str:
    api_levels = public_api_levels()
    model_api_levels = public_model_api_levels()
    contract = _literal_contract_values("MACHINE_COMMANDS", "WORKFLOW_STAGES")
    manifest = {
        "schema": "agentfem.documentation-entry",
        "schema_version": "1.0",
        "project": "AgentFEM",
        "version": project_version(),
        "maturity": "early-release",
        "description": "AI-native finite-element computing for humans and agents.",
        "documentation": "https://haoming-luo.github.io/agentfem/",
        "repository": "https://github.com/haoming-luo/agentfem",
        "package": "https://pypi.org/project/agentfem/",
        "installation": {
            "platforms": ["linux", "macos", "windows-native", "windows-wsl2"],
            "windows_native_candidate": {
                "status": "check-channel",
                "since": "0.5.6",
                "python": "3.13",
                "ranks": 1,
                "scope": "Native x64 serial solves. Verify win-64 availability on the selected source. Never use Unix compiler or PETSc package specs here.",
                "process_only_unset": ["CONDARC", "MAMBARC", "MAMBA_JSON", "PYTHONHOME", "PYTHONPATH"],
                "platform": "win-64",
                "guide": "windows_agent_installation/#native-windows-conda",
                "package": "agentfem",
                "sources": {
                    "default": "https://conda.anaconda.org/conda-forge",
                    "mirror": "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge",
                },
                "reuse": "Check the existing native environment first. Never run create -y on an existing prefix.",
                "manager": "Use an installed Micromamba or Mamba 2.x. Bootstrap only if needed.",
                "bootstrap": {
                    "url": "{source}/win-64/{archive}",
                    "root": r"%LOCALAPPDATA%\AgentFEM",
                    "extract": "Verify both archives by SHA256. Extract Library/bin into one fresh tools directory.",
                    "executable": r"tools\Library\bin\micromamba.exe",
                    "MAMBA_ROOT_PREFIX": "m",
                    "scope": "Set the private root for this process only. Remember both full paths for later sessions.",
                },
                "bootstrap_sha256": {
                    "micromamba-2.3.0-1.tar.bz2": "dacc5c8b505d73afbff788fd4677789a6c920b578398c9ae6ef31db721581943",
                    "vs2015_runtime-14.32.31332-h1d6e394_9.tar.bz2": "6b6feb349d3414655c2f9c549092689e5f99b487ff7ed9c1f1fda69a5dd4a624",
                },
                "setup": ["create", "-y", "--no-rc", "--override-channels", "-c", "{source}",
                          "-n", "agentfem-env", "agentfem"],
                "locate": "Use env list --json to resolve exactly one agentfem-env. Do not activate it.",
                "check": [r"{prefix}\agentfem.cmd", "doctor", "--json"],
                "viewer": r"{prefix}\agentfem-view.cmd",
                "success": {"exit_code": 0, "solver_ready": True, "process_exit_observed": True,
                            "platform.route": "native Windows",
                            "required.precompiled_forms.available": True},
                "stop_after_readiness": True,
                "fallback": "Reuse a healthy compatible native installation. No WSL, pip or channel switch without consent.",
            },
            "tested_python": TESTED_PYTHON,
            "tested_dolfinx": TESTED_DOLFINX,
            "recommended": CONDAFORGE_INSTALL,
            "mainland_china": TUNA_INSTALL,
            "mirror_triggers": ["Use the mirror channel", "走镜像通道"],
            "mirror_policy": (
                "explicit-or-canonical-unreachable; single-source; "
                "no-location-inference"
            ),
            "documentation_fallbacks": [
                "https://haoming-luo.github.io/agentfem/get_started/",
                "https://haoming-luo.github.io/agentfem/agentfem.json",
            ],
            "storage_policy": "Keep manager, environment, package and JIT caches on writable symlink-capable filesystems; object-storage workspaces may retain exported data. Probe capabilities, do not infer them from mount type alone.",
            "shared_environment_policy": "Do not bypass system-Python protections or bulk-uninstall shared scientific packages. Removing a conflicting package alone does not prove restoration of existing applications.",
            "health_check": "agentfem doctor --json",
            "environment_managers": ["mamba", "micromamba", "conda"],
            "manager_compatibility": "Mamba 2.x and Micromamba use native flags; Mamba 1.x uses the Conda-style CLI without --no-rc/--json=false. The source helper probes the installed version without upgrading it.",
            "noninteractive_execution": "Use the helper's execution_prefix or the selected manager run --prefix; activation in a previous tool shell is not persistent. Native Mamba/Micromamba run needs manager --json=false before run to preserve child --json output.",
            "package_identity": "Check the environment Python, actual imported AgentFEM path and distribution metadata; matching version labels alone are insufficient.",
            "pypi_bridge": "Only in a verified compatible FEniCSx environment: install AgentFEM with --no-deps; do not replace compiled numerical dependencies or force past shared-site shadowing.",
            "version_selection": "Query the selected channel; distinguish publication from mirror synchronization, preserve explicit version requests and never silently add another compiled channel.",
            "onboarding": onboarding_contract(),
        },
        "human_entrypoints": {
            "start": "get_started/",
            "guides": "guide/",
            "examples": "examples/",
            "reference": "reference/",
        },
        "agent_entrypoints": {
            "guide": "agents/",
            "llms_txt": "llms.txt",
            "knowledge_catalog": "https://raw.githubusercontent.com/haoming-luo/agentfem/main/src/agentfem/knowledge/catalog.json",
            "skill": "agents/skill/",
        },
        "task_guidance": {
            "api_authority": "Use the installed version's capabilities and provider options; web documentation may describe newer development code.",
            "existing_project": ["read project instructions and case", "run", "read result_summary"],
            "project_check": "Run includes the project preflight. Use check separately when editing or asked to review without executing.",
            "view_results": ["show"],
            "result_selection": "Use the returned run directory for follow-up. Use latest only when requested or unambiguous. Read the full record only for missing detail.",
            "decisions": "Keep loads, units, material, geometry, constraints and acceptance criteria explicit. Ask before changing physics or cost. Agents can select examples and explain checks.",
            "environment_check_when": ["first installation", "environment or version change", "runtime failure"],
            "upgrade_review_when": ["version migration", "check reports migration findings"],
            "reuse": "Reuse a healthy environment and known capability information within the task. Refresh after relevant changes.",
            "reading": "Start with the relevant template or example; read architecture and extension guides when extending the solver.",
            "completion": "Report the requested result, artifact path and relevant check. Additional benchmarks and tuning are separate tasks.",
        },
        "commands": contract["MACHINE_COMMANDS"],
        "public_workflow_modules": list(public_modules()),
        "public_api": {level: list(modules) for level, modules in api_levels.items()},
        "model_api": {
            level: list(methods) for level, methods in model_api_levels.items()
        },
        "workflow": list(contract["WORKFLOW_STAGES"]),
    }
    return json.dumps(manifest, indent=2) + "\n"


def _literal_contract_values(*names: str) -> dict[str, object]:
    """Read dependency-free product-contract literals for generated assets."""

    tree = ast.parse(API_CONTRACT.read_text())
    assignments = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else (node.target,))
        if isinstance(target, ast.Name)
    }
    values = {}
    for name in names:
        try:
            values[name] = ast.literal_eval(assignments[name])
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(f"{name} must be a literal in _api_contract.py") from exc
    return values


def render_llms_entry() -> str:
    lines = [
        "# AgentFEM",
        "",
        "> AI-native finite-element computing for humans and agents.",
        "",
        "AgentFEM keeps finite-element models readable, structured, inspectable, and",
        "operable through ordinary Python and a machine-readable CLI.",
        "",
        "## Start",
        "",
        "- [Human quick start](get_started/)",
        "- [AI agent quick start](agents/)",
        "- [Engineering guides](guide/)",
        "- [Custom PDEs and coupled fields](guide/ufl_adoption/)",
        "- [Optional GPU execution and its verification limits](internal/gpu_execution/)",
        "- [Examples](examples/)",
        "- [Python API](reference/api/)",
        "- [Machine manifest](agentfem.json)",
        "- [Installation and platform guide](getting_started/)",
        "- [Windows short onboarding](windows_agent_installation/)",
        "",
        "Installation is agent-assisted: inspect the OS, retain the user's mirror",
        "choice, reuse existing environments, and check installation readiness.",
        "Stop after reporting version, environment and readiness. Offer a first",
        "example; create or run it only when requested. No automatic follow-on tasks.",
        "No repository clone is required. For a fresh install on Windows x64,",
        "read installation.windows_native_candidate first. If the native Conda package is",
        "missing, keep any working version. Never silently switch to WSL. For WSL2",
        "follow Windows short onboarding and show one next action after a failure.",
        "Read installation.onboarding in agentfem.json for the shared contract.",
        "",
        "## Everyday use",
        "",
        "For an existing project: read its instructions and case, run --json, read status and result_summary. Run includes preflight.",
        "For a result-only request: agentfem show RUN --summary --json. No new solve.",
        "Use agentfem capabilities --task QUERY for an example or --api MODULE.CALLABLE for a signature.",
        "Reuse a healthy environment; doctor is for installation, environment changes",
        "or runtime failures. Read only the relevant physics/API references.",
        "Use installed capabilities when web documentation describes a newer version.",
        "Read task_guidance in agentfem.json for task-specific routing.",
        "",
        "## Canonical sources",
        "",
        "- [Repository](https://github.com/haoming-luo/agentfem)",
        "- [Scientific knowledge catalog](https://raw.githubusercontent.com/haoming-luo/agentfem/main/src/agentfem/knowledge/catalog.json)",
        "- [AgentFEM skill](agents/skill/)",
        "",
        "## Result meaning",
        "",
        "A completed run supplies a computed result. Provenance verification checks",
        "the saved record; engineering acceptance uses relevant convergence, balance",
        "and reference evidence. Match the checks to the user's intended use.",
        "",
    ]
    return "\n".join(lines)


def check_readme_principles(readme: str) -> None:
    """Protect only the approved wording, independent of line wrapping or Git history."""
    sections = re.findall(r"^## Why AgentFEM[ \t]*\n(.*?)(?=^## |\Z)", readme, re.M | re.S)
    # v0.5.4–v0.5.6: six principles and the closing conviction, in order.
    approved = "8cb61b89c130d7e6e4bd8d18cb58801f4a3e20229ce5b23838f3286585cd98ad"
    text = " ".join(sections[0].split()) if len(sections) == 1 else ""
    if sha256(text.encode("utf-8")).hexdigest() != approved:
        raise SystemExit(
            "README.md: restore the approved 'Why AgentFEM' section, including 'Our conviction'. "
            "See CONTRIBUTING.md#product-principles-and-the-readme."
        )


def write_generated_sources(*, check: bool) -> None:
    generated = {
        API_REFERENCE: render_api_reference(),
        AGENT_MANIFEST: render_agent_manifest(),
        LLMS_ENTRY: render_llms_entry(),
    }
    if check:
        stale = [
            path
            for path, expected in generated.items()
            if not path.exists() or path.read_text() != expected
        ]
        if stale:
            joined = ", ".join(str(path.relative_to(ROOT)) for path in stale)
            raise SystemExit(
                f"Generated documentation is stale: {joined}. Run `python build_docs.py`."
            )
    else:
        for path, expected in generated.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected)
        LOGO_TARGET.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LOGO_SOURCE, LOGO_TARGET)


def build_site(*, strict: bool) -> None:
    command = [sys.executable, "-m", "mkdocs", "build", "--clean"]
    if strict:
        command.append("--strict")
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the AgentFEM documentation site"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check generated documentation without rebuilding the site",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="allow MkDocs warnings during local exploration",
    )
    args = parser.parse_args()
    check_readme_principles((ROOT / "README.md").read_text(encoding="utf-8"))
    write_generated_sources(check=args.check)
    if args.check:
        print("AgentFEM generated documentation is current.")
        return
    build_site(strict=not args.no_strict)
    print(f"Built AgentFEM documentation site: {SITE_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
