# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise every shipped project on a trusted installed CLI, separately from installation.

An inventory entry is a declaration. Only a successful run and verified
manifest count as execution evidence. Never run projects supplied by the user.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def invoke(launcher, cwd, *args):
    run = subprocess.run([str(launcher), *args, "--json"], cwd=cwd, capture_output=True,
                         encoding="utf-8", errors="replace", timeout=150,
                         env={**os.environ, "AGENTFEM_TELEMETRY": "off", "PYTHONUTF8": "1"})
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
        code, payload = invoke(launcher, root, stage, *args)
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
    result["stage"] = "verify"
    code, payload = invoke(launcher, root, "verify", str(manifest.relative_to(root)))
    if code or not payload.get("verified") or not payload.get("seal_id"):
        raise ValueError(f"{template}: unverified completed result")
    if result["case_sha256"] != hashlib.sha256(case.read_bytes()).hexdigest():
        raise ValueError(f"{template}: input changed")
    result.update(verified=True, seal=payload["seal_id"])
    return result


def audit(launcher, root):
    code, catalog = invoke(launcher, root, "capabilities")
    if code or not catalog["templates"] or not catalog["step_providers"]:
        raise ValueError("Missing installed capabilities")
    providers = {p["name"]: p["analyses"] for p in catalog["step_providers"]}
    return {"platform": catalog["runtime"]["platform"]["route"],
            "declared_providers": providers,
            "templates": [audit_project(launcher, root, name) for name in sorted(catalog["templates"])]}


def require_templates(report, required):
    verified = {row["template"] for row in report["templates"] if row["verified"]}
    missing = sorted(set(required) - verified)
    if missing:
        raise ValueError("Unverified or absent installed templates: " + ", ".join(missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launcher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require", nargs="+", default=[], help="Templates that cannot regress or disappear")
    parser.add_argument("--require-all", action="store_true", help="Require full installed template coverage")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="agentfem-audit-") as directory:
        report = audit(options.launcher.resolve(strict=True), Path(directory).resolve())
    options.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in report["templates"]:
        print(row["template"], "verified" if row["verified"] else row["code"] or row["stage"])
    require_templates(report, options.require)
    if options.require_all:
        require_templates(report, [row["template"] for row in report["templates"]])
