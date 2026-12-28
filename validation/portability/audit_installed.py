# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise every shipped project on a trusted installed CLI, separately from installation.

An inventory entry is a declaration. Only a successful run and verified
manifest count as execution evidence. Never run projects supplied by the user.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import tempfile


def invoke(launcher, cwd, *args, project_args=(), timeout=150):
    suffix = ["--", *project_args] if project_args else []
    # A Windows CMD wrapper can exit while the solver keeps its output pipes
    # open. Let the existing supervisor own the solver deadline directly.
    supervised = args[0] == "run"
    controls = ["--supervise", "--timeout", str(timeout)] if supervised else []
    run = subprocess.run([str(launcher), *args, *controls, "--json", *suffix], cwd=cwd, capture_output=True,
                         encoding="utf-8", errors="replace", timeout=timeout + (30 if supervised else 0),
                         env={**os.environ, "AGENTFEM_TELEMETRY": "off", "PYTHONUTF8": "1"})
    if supervised and run.returncode == 124:
        raise subprocess.TimeoutExpired(run.args, timeout)
    try:
        payload = json.loads(run.stdout)
    except ValueError as exc:
        raise RuntimeError(f"{args[0]} exited {run.returncode} without JSON: {run.stderr[-400:]}") from exc
    return run.returncode, payload


def audit_project(launcher, root, template):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", template):
        raise ValueError("Invalid installed template name")
    result = {"template": template, "verified": False}
    folder = root / template
    for stage, args in (
        ("init", (template, "--template", template, "--name", template)),
        ("check", ("--project", template, "--runtime", "--local-runtime")),
        ("run", ("--project", template, "--local-runtime")),
    ):
        result["stage"] = stage
        try:
            code, payload = invoke(launcher, root, stage, *args)
        except subprocess.TimeoutExpired as exc:
            result.update(code="timeout", message=f"{stage} exceeded {exc.timeout}s")
            return result
        except RuntimeError as exc:
            result.update(code="process", message=str(exc))
            return result
        if code:
            error = payload.get("error") or {}
            result.update(exit_code=code, code=error.get("code"), message=str(
                error.get("message") or payload.get("errors") or payload.get("issues"))[:400])
            return result
        if stage == "init":
            case = folder / "case.py"
            result["case_sha256"] = hashlib.sha256(case.read_bytes()).hexdigest()
        if stage == "run":
            if payload.get("status") != "completed":
                raise ValueError(f"{template}: unexpected run state {payload.get('status')}")
            manifest = Path(payload["result_manifest"]).resolve(strict=True)
            if not manifest.is_relative_to(folder.resolve()):
                raise ValueError(f"{template}: manifest outside project")
    return verify_result(launcher, root, manifest, result, case, template)


def verified_exit(manifest):
    """Read the supervisor record before publishing a sealed success."""
    record = json.loads(manifest.with_name("process.json").read_text(encoding="utf-8"))
    if (record.get("status") != "exited" or record.get("return_code") != 0
            or record.get("process_exit_observed") is not True or record.get("manifest_exists") is not True
            or Path(record["result_manifest"]).resolve(strict=True) != manifest.resolve(strict=True)):
        raise ValueError("Missing or inconsistent evidence of successful process exit")
    return {"status": "exited", "process_exit_observed": True, "return_code": 0}


def verify_result(launcher, root, manifest, result, case, name):
    result["stage"] = "verify"
    code, payload = invoke(launcher, root, "verify", str(manifest.relative_to(root)))
    if code or not payload.get("verified") or not payload.get("seal_id"):
        raise ValueError(f"{name}: unverified completed result")
    if result["case_sha256"] != hashlib.sha256(case.read_bytes()).hexdigest():
        raise ValueError(f"{name}: input changed")
    result.update(verified=True, seal=payload["seal_id"], process=verified_exit(manifest))
    return result


def capability_inventory(catalog):
    """Preserve runtime limits without extrapolating from one passing project."""
    runtime = catalog["runtime"]
    compiled = runtime.get("required", {}).get("precompiled_forms", {})
    return {
        "version": catalog.get("agentfem_version"),
        "platform": runtime["platform"]["route"],
        "declared_providers": {p["name"]: p["analyses"] for p in catalog["step_providers"]},
        "declarations": {k: catalog.get(k) for k in ("step_providers", "constitutive", "mesh_cells")},
        "unavailable_sections": catalog.get("unavailable_sections", {}),
        "runtime_limits": {
            "precompiled_forms": {k: compiled.get(k) for k in ("available", "scopes", "spaces", "scalar", "ranks")},
            "accelerators": {k: v["status"] for k, v in runtime.get("execution", {}).get("accelerators", {}).items()},
        },
    }


def audit(launcher, root):
    code, catalog = invoke(launcher, root, "capabilities")
    if code or not catalog["templates"] or not catalog["step_providers"]:
        raise ValueError("Missing installed capabilities")
    return {**capability_inventory(catalog),
            "templates": [audit_project(launcher, root, name) for name in sorted(catalog["templates"])]}


def require_templates(report, required):
    verified = {row["template"] for row in report["templates"] if row["verified"]}
    missing = sorted(set(required) - verified)
    if missing:
        raise ValueError("Unverified or absent installed templates: " + ", ".join(missing))


@lru_cache(maxsize=1)
def _release_inventory():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/check_installed_projects.py"))


def reviewed_projects():
    """Run the same release inventory, explicitly acknowledging newly reviewed examples."""
    release = _release_inventory()
    examples = release["EXAMPLES"]
    expected = {r["project"] for r in json.loads(
        release["BASELINE"].read_text(encoding="utf-8"))["records"]}
    expected.update(("explicit_shell_press", "field_review", "numisheet93_square_cup",
                     "shell_edge_bending", "spatial_shell_press"))
    found = {p.parent.relative_to(examples).as_posix() for p in examples.rglob("agentfem.toml")
             if not release["IGNORE"](str(p.parent), p.relative_to(examples).parts)}
    if expected != found or not expected:
        raise ValueError(f"Review changed inventory before executing: {sorted(expected ^ found)}")
    return examples, sorted(found), release["IGNORE"]


def project_inputs(folder):
    """Hash the reviewed example inputs, ignoring generated data and documentation."""
    ignore = _release_inventory()["IGNORE"]
    hashes = {}
    for path, directories, files in os.walk(folder):
        skipped = ignore(path, directories + files) | {".agentfem-runtime", ".gitignore"}
        directories[:] = [d for d in directories if d not in skipped]
        for name in [*directories, *files]:
            if name in skipped:
                continue
            source = Path(path, name)
            relative = source.relative_to(folder).as_posix()
            if source.is_symlink():
                raise ValueError(f"Linked input: {relative}")
            if source.is_file() and source.suffix.lower() != ".md":
                hashes[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    if "case.py" not in hashes:
        raise ValueError("Missing reviewed case.py")
    return dict(sorted(hashes.items()))


def matching_projects(examples, names, rows):
    """Select trusted local examples only. Never import or run a returned case."""
    candidates = [r for r in rows if r["verified"] and r["scope"] == "full"]
    selected = {r["project"] for r in candidates}
    if not selected or len(selected) != len(candidates) or not selected.issubset(names):
        raise ValueError("Expected unique, reviewed full projects")
    for row in candidates:
        inputs = project_inputs(examples / row["project"])
        if inputs["case.py"] != row["case_sha256"] or inputs != row.get("input_sha256", inputs):
            raise ValueError(f"Input mismatch for {row['project']}")
    return sorted(selected)


def require_projects(rows, required, *, require_all):
    full = {r["project"] for r in rows if r["verified"] and r["scope"] == "full"}
    missing = set(required) - full
    if require_all:
        missing.update(r["project"] for r in rows if r["project"] not in full)
    if missing or not rows:
        raise ValueError(f"Unverified or partial standard projects: {sorted(missing)}")


def audit_examples(launcher, root, match=None, *, full_length=False, run_timeout=150):
    examples, names, ignore = reviewed_projects()
    if match is not None:
        names = matching_projects(examples, names, match)
    rows = []
    for name in names:
        folder = root / name
        inputs = project_inputs(examples / name)
        shutil.copytree(examples / name, folder, ignore=ignore)
        if project_inputs(folder) != inputs:
            raise ValueError(f"{name}: inputs changed during staging")
        case = folder / "case.py"
        limits = {"numisheet93_draw_bend": ("--until", "0.125"),
                  "numisheet93_square_cup": ("--until", "15")}
        args = () if full_length or match is not None else limits.get(name, ())
        row = {"project": name, "case_sha256": inputs["case.py"], "input_sha256": inputs,
               "verified": False, "scope": "partial" if args else "full", "arguments": args}
        rows.append(row)
        try:
            for stage in ("check", "run"):
                row["stage"] = stage
                code, data = invoke(launcher, folder, stage, "--local-runtime",
                                    project_args=args if stage == "run" else (),
                                    timeout=run_timeout if stage == "run" else 150)
                if code or data.get("status") != ("passed" if stage == "check" else "completed"):
                    error = data.get("error") or {}
                    row.update(exit_code=code, code=error.get("code"),
                               message=str(error.get("message") or data.get("errors"))[:320])
                    break
            else:
                manifest = (folder / data["result_manifest"]).resolve(strict=True)
                if not manifest.is_relative_to((folder / "outputs").resolve()):
                    raise ValueError("Manifest outside project")
                verify_result(launcher, folder, manifest, row, case, name)
        except subprocess.TimeoutExpired as exc:
            row.update(code="timeout", message=f"{stage} exceeded {exc.timeout}s")
        except RuntimeError as exc:
            row.update(code="process", message=str(exc))
        if project_inputs(folder) != inputs:
            raise ValueError(f"{name}: input changed")
        print(name, row["scope"], "verified" if row["verified"] else row.get("code"), flush=True)
    return rows


def coverage(rows):
    """Count distinct execution outcomes, never infer scientific parity from a seal."""
    states = {"full_verified": [], "partial_verified": [], "unverified": []}
    seen = set()
    for row in rows:
        name = row["project"]
        if name in seen or row["scope"] not in ("full", "partial"):
            raise ValueError(f"Invalid project coverage: {name}")
        seen.add(name)
        if row["verified"] and (not row.get("seal") or (row["scope"] == "full" and row["arguments"])):
            raise ValueError(f"Invalid project evidence: {name}")
        states[row["scope"] + "_verified" if row["verified"] else "unverified"].append(name)
    return states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require", nargs="+", default=[], help="Templates that cannot regress or disappear")
    parser.add_argument("--require-all", action="store_true", help="Require all templates, or run and require every project at full length")
    parser.add_argument("--retain", type=Path, help="New directory for cross-platform comparison")
    parser.add_argument("--examples", action="store_true", help="Survey reviewed repository projects only")
    parser.add_argument("--match", type=Path, help="Rerun full verified projects from a peer audit")
    parser.add_argument("--full-length", action="store_true", help="Disable short probes without requiring all to pass")
    parser.add_argument("--run-timeout", type=int, default=150, help="Per-project solve budget in seconds")
    options = parser.parse_args()
    if options.run_timeout <= 0:
        parser.error("--run-timeout must be positive")
    if (options.full_length or options.run_timeout != 150) and not options.examples:
        parser.error("--full-length and --run-timeout require --examples")
    if options.require_all and options.match:
        parser.error("--match selects a subset and cannot certify --require-all")
    if options.match and not options.examples:
        parser.error("--match requires --examples")
    with tempfile.TemporaryDirectory(prefix="agentfem-audit-") as directory:
        root = Path(directory).resolve()
        if options.retain:
            root = options.retain.resolve()
            root.mkdir(parents=True, exist_ok=False)
        launcher = options.launcher.resolve(strict=True)
        if options.examples:
            match = json.loads(options.match.read_text(encoding="utf-8"))["projects"] if options.match else None
            rows = audit_examples(launcher, root, match, full_length=options.full_length or options.require_all,
                                  run_timeout=options.run_timeout)
            report = {"projects": rows, "coverage": coverage(rows)}
        else:
            report = audit(launcher, root)
    options.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if options.examples:
        require_projects(report["projects"], options.require, require_all=options.require_all or bool(options.match))
        raise SystemExit(0)
    for row in report["templates"]:
        print(row["template"], "verified" if row["verified"] else row["code"] or row["stage"])
    require_templates(report, options.require)
    if options.require_all:
        require_templates(report, [row["template"] for row in report["templates"]])
