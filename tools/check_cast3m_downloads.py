# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay a reviewed gallery with exactly one installed wheel. Use a fresh work directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.machinery import all_suffixes
from importlib.metadata import distribution
import json
from pathlib import Path
import zipfile

from tools.check_installed_projects import cli, installed_environment
from validation.cast3m.audit_library import audit


def _installed(wheel):
    version, env = installed_environment(None)
    site = Path(distribution("agentfem").locate_file("")).resolve()
    installed = site / "agentfem"
    with zipfile.ZipFile(wheel) as package:
        files = [n for n in package.namelist() if n.startswith("agentfem/") and not n.endswith("/")]
        members = set(files)
        if not files or len(files) != len(members) or any(
            ".." in Path(n).parts or "\\" in n or not (site / n).is_file()
            or package.read(n) != (site / n).read_bytes() for n in files
        ):
            raise ValueError("The installed package does not match the wheel.")
    # A stale extension can take precedence even if every wheel file matches.
    suffixes = tuple(all_suffixes()) + (".so", ".pyd")
    for path in installed.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Linked package entry: {path.name}")
        if path.parent.name == "__pycache__" and path.suffix == ".pyc":
            continue
        if path.name.lower().endswith(suffixes) and path.relative_to(site).as_posix() not in members:
            raise ValueError(f"Unexpected installed code: {path.name}")
    return version, env, installed, len(files)


def _review(receipt, project, installed, version):
    from agentfem.cli import _verification_gate

    path = Path(receipt["result_manifest"]).resolve()
    if path.name != "result.json" or not path.is_relative_to(project / "outputs"):
        raise ValueError("Result not published under this project's outputs.")
    data = path.read_bytes()
    doc = json.loads(data)
    run = doc["metadata"]["run"]
    runtime = doc["runtime"]["report"]["execution"]
    if (runtime["mode"] != "installed_distribution" or runtime["environment_consistent"] is not True
            or runtime["source"] is not None or runtime["source_root"] is not None
            or runtime["distribution_version"] != version or runtime["runtime_version"] != version
            or Path(runtime["installed_distribution"]).resolve() != installed
            or Path(runtime["imported_package"]).resolve() != installed):
        raise ValueError("Run selected a different installation.")
    record = path.parent / "execution.json"
    execution = json.loads(record.read_bytes())
    if not (receipt["status"] == doc["status"] == execution["status"] == "completed"
            and receipt["structured_result"] is execution["structured_result"] is True
            and isinstance(run["run_id"], str) and run["run_id"].strip()
            and all(item["run_id"] == run["run_id"]
                    and item["directory_name"] == path.parent.name
                    and Path(item["project_root"]).resolve() == project
                    and Path(item["result_manifest"]).resolve() == path
                    and Path(item["execution_record"]).resolve() == record
                    for item in (run, receipt, execution))):
        raise ValueError("Unverified or mismatched result.")
    # Recheck the saved seal, artifacts, trust and scientific claims under
    # the same policy as --require-verified, independently of the CLI receipt.
    gate = _verification_gate(execution, record)
    if (receipt["verification_gate"]["passed"] is not True or gate["passed"] is not True
            or gate != receipt["verification_gate"] or path.read_bytes() != data):
        raise ValueError("Missing or failed physical checks.")
    return dict(run=run["run_id"], claims=len(doc["verification"]["claims"]),
                result_sha256=sha256(data).hexdigest())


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
