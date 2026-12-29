# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay a reviewed gallery with exactly one installed wheel. Use a fresh work directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
import zipfile

from tools.check_installed_projects import cli, installed_environment
from validation.cast3m.audit_library import audit


def _installed(wheel):
    version, env = installed_environment(None)
    site = Path(distribution("agentfem").locate_file("")).resolve()
    with zipfile.ZipFile(wheel) as package:
        files = [n for n in package.namelist() if n.startswith("agentfem/") and not n.endswith("/")]
        if not files or any(".." in Path(n).parts or package.read(n) != (site/n).read_bytes()
                            for n in files):
            raise ValueError("The installed package does not match the wheel.")
    return version, env, site / "agentfem", len(files)


def _review(receipt, project, installed, version):
    from agentfem.provenance import verify_manifest

    path = Path(receipt["result_manifest"]).resolve()
    if path.name != "result.json" or not path.is_relative_to(project / "outputs"):
        raise ValueError("Result not published under this project's outputs.")
    doc = json.loads(path.read_bytes())
    run = doc["metadata"]["run"]
    runtime = doc["runtime"]["report"]["execution"]
    if (runtime["mode"] != "installed_distribution" or runtime["source"] or runtime["source_root"]
            or runtime["distribution_version"] != version
            or Path(runtime["imported_package"]).resolve() != installed):
        raise ValueError("Run selected a different installation.")
    execution = json.loads((path.parent / "execution.json").read_bytes())
    if not (receipt["status"] == doc["status"] == execution["status"] == "completed"
            and receipt["run_id"] == run["run_id"] == execution["run_id"]
            and execution["directory_name"] == path.parent.name
            and Path(execution["result_manifest"]).resolve() == path
            and receipt["verification_gate"]["passed"] and verify_manifest(path).verified):
        raise ValueError("Unverified or mismatched result.")
    claims = doc["verification"]["claims"]
    if not claims or any(c["status"] != "passed" for c in claims):
        raise ValueError("Missing or failed physical checks.")
    return dict(run=run["run_id"], claims=len(claims), result_sha256=sha256(path.read_bytes()).hexdigest())


def replay(library, wheel, work, jobs):
    inventory = audit(library, distribution=True)
    if inventory["errors"] or not inventory["counts"]["zips"]:
        raise ValueError(inventory["errors"] or "No downloads.")
    version, env, installed, members = _installed(wheel)
    work.mkdir(parents=True, exist_ok=False)

    def run(case):
        folder = "AgentFEM-" + case
        package = library / "downloads" / (folder + ".zip")
        project = work / folder
        project.mkdir()
        logs = work / ".audit" / case
        logs.mkdir(parents=True)
        row = dict(case=case, zip_sha256=sha256(package.read_bytes()).hexdigest())
        try:
            with zipfile.ZipFile(package) as archive:
                for name in ("case.py", "agentfem.toml", "README.md"):
                    data = archive.read(folder + "/" + name)
                    if name != "README.md" and data != (library / "assets" / case / name).read_bytes():
                        raise ValueError("Unreviewed source.")
                    (project / name).write_bytes(data)
            if cli(project, logs, env, "check")["status"] != "passed":
                raise ValueError("Project check failed.")
            receipt = cli(project, logs, env, "run", "--name", "baseline", "--require-verified")
            row.update(_review(receipt, project, installed, version))
        except Exception as exc:
            row["failure"] = type(exc).__name__
            (logs / "failure.txt").write_text(str(exc), encoding="utf-8")
        return row

    cases = sorted(k for k, v in inventory["cases"].items() if v["source"] == "parsed")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run, cases))
    if _installed(wheel)[2:] != (installed, members):
        raise ValueError("Installation changed during the campaign.")
    return dict(version=version, wheel_sha256=sha256(wheel.read_bytes()).hexdigest(), members=members,
                passed=sum("failure" not in r for r in rows), total=len(rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "wheel", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", choices=(1, 2, 3), type=int, default=1)
    args = parser.parse_args()
    report = replay(args.library.resolve(), args.wheel.resolve(), args.work.resolve(), args.jobs)
    (args.work / "receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f'{report["passed"]}/{report["total"]} passed; see {args.work / "receipt.json"}')
    return int(report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
