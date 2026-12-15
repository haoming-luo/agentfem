# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the ordinary installed examples, retaining all runs in a new directory.

Use the candidate Python with AgentFEM, the reference material extension and
visualization dependencies already installed. Only stdout is a shareable report;
the retained projects and .audit CLI logs contain local paths. This checks file
integrity and field readability, not numerical agreement or scientific accuracy.
"""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
BASELINE = ROOT / "evidence/installed_projects/2026-12-11-macos.json"
IGNORE = shutil.ignore_patterns(
    "outputs", ".agentfem", "cache", ".cache", "*_cache", "__pycache__", "*.pyc", ".venv"
)


def installed_environment(target):
    if target is not None:
        target = target.resolve()
        sys.path.insert(0, str(target))
    import agentfem

    dist = metadata.distribution("agentfem")
    site = Path(dist.locate_file("")).resolve()
    module = Path(agentfem.__file__).resolve()
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if (module != site / "agentfem/__init__.py" or site == ROOT / "src"
            or (target is not None and site != target)
            or origin.get("dir_info", {}).get("editable")
            or dist.version != agentfem.__version__):
        raise RuntimeError("Expected a matching non-editable AgentFEM installation.")
    # Keep the same installation first for each child, even after changing cwd.
    paths = [str(site)]
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    paths.extend(str(Path(p).resolve()) for p in inherited if p)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONSAFEPATH="1",
               AGENTFEM_TELEMETRY="off", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return dist.version, env


def projects():
    records = json.loads(BASELINE.read_text(encoding="utf-8"))["records"]
    found = set()
    for folder, dirs, files in os.walk(EXAMPLES):
        excluded = IGNORE(folder, dirs)
        dirs[:] = [name for name in dirs if name not in excluded]
        if "agentfem.toml" in files:
            found.add(Path(folder).relative_to(EXAMPLES).as_posix())
    # Do not silently skip a removed project or execute unreviewed heavy cases.
    if not found or len(records) != len(found) or found != {r["project"] for r in records}:
        raise ValueError("Project inventory differs from the installed-project baseline.")
    return records


def cli(project, logs, env, command, *args):
    output = logs / f"{command}.json"
    with output.open("xb") as stdout, (logs / f"{command}.log").open("xb") as stderr:
        subprocess.run(
            [sys.executable, "-m", "agentfem.cli", command, "--json", *args],
            cwd=project, env=env, stdout=stdout, stderr=stderr, check=True,
        )
    return json.loads(output.read_text(encoding="utf-8"))


def fields(archive, record):
    import numpy as np
    from agentfem import results

    info = results.inspect_visualization(archive, frame=0)
    record.update(cells=int(info["cells"]), frames=int(info["frame_count"]), arrays=0)
    for index in range(record["frames"]):
        grid = results.read_visualization_frame(archive, frame=index)
        if grid.n_cells != record["cells"]:
            raise ValueError("Cell count changed between frames.")
        arrays = [data[name] for data in (grid.point_data, grid.cell_data) for name in data]
        if not arrays or not np.isfinite(grid.points).all() or not all(
            np.isfinite(array).all() for array in arrays
        ):
            record["finite"] = False
            raise ValueError("Missing or nonfinite fields.")
        record["arrays"] += len(arrays)
    record["finite"] = True


def check_project(work, expected, env):
    name = expected["project"]
    project, logs = work / name, work / ".audit" / name
    record = {"project": name, "completed": False, "verified": False}
    stage = "copy"
    try:
        shutil.copytree(EXAMPLES / name, project, ignore=IGNORE)
        logs.mkdir(parents=True)
        stage = "check"
        if cli(project, logs, env, "check")["status"] != "passed":
            raise ValueError("Project check failed.")
        stage = "run"
        args = ("--", "--until", "0.125") if name == "numisheet93_draw_bend" else ()
        run = cli(project, logs, env, "run", "--name", "release-audit", *args)
        if run["status"] != "completed" or not run["structured_result"]:
            raise ValueError("No completed result.")
        record["completed"] = True
        stage = "manifest"
        manifest = (project / run["result_manifest"]).resolve()
        if not manifest.is_relative_to(project / "outputs"):
            raise ValueError("Run published outside the new project.")
        result = json.loads(manifest.read_text(encoding="utf-8"))
        if result["metadata"]["run"]["run_id"] != run["run_id"] or result["status"] != "completed":
            raise ValueError("Result does not belong to this completed run.")
        stage = "verify"
        record["verified"] = cli(project, logs, env, "verify", str(manifest))["verified"] is True
        if not record["verified"]:
            raise ValueError("Result failed verification.")
        stage = "archive"
        artifacts = result["artifacts"]
        primary = result["metadata"].get("visualization", {}).get("primary_artifact")
        archive = (manifest.parent / artifacts[primary or "fields_xdmf"]).resolve()
        if archive.parent != manifest.parent or archive.name != expected["archive"]:
            raise ValueError("Unexpected field archive.")
        record["archive"] = archive.name
        summary = run.get("result_summary")
        if summary is None:
            record["summary"] = "absent"  # Older releases do not emit a summary.
        else:
            entry = summary.get("recommended_visualization")
            matches = (entry and (project / entry).resolve() == archive
                       and summary.get("run_id") == run["run_id"]
                       and (project / summary.get("record", "")).resolve() == manifest)
            record["summary"] = "match" if matches else "mismatch"
        stage = "fields"
        fields(archive, record)
        stage = "baseline"
        if any(record[key] != expected[key] for key in ("cells", "frames")):
            raise ValueError("Cell or frame count differs from baseline.")
        if record["summary"] == "mismatch":
            stage = "summary"
            raise ValueError("Summary points to a different archive.")
    except Exception as exc:
        record.update(failed_at=stage, error=type(exc).__name__)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-directory", type=Path, required=True, help="New directory to keep.")
    parser.add_argument("--target", type=Path, help="Existing pip --target installation directory.")
    args = parser.parse_args()
    stage = "inventory"
    try:
        expected = projects()
        stage = "installation"
        version, env = installed_environment(args.target)
        stage = "work_directory"
        work = args.work_directory.resolve()
        if work.is_relative_to(EXAMPLES):
            raise ValueError("Use a work directory outside the source examples.")
        work.mkdir(parents=True, exist_ok=False)
        records = [check_project(work, item, env) for item in expected]
        report = {"version": version, "passed": all("failed_at" not in r for r in records),
                  "records": records}
    except Exception as exc:
        report = {"passed": False, "failed_at": stage, "error": type(exc).__name__}
    print(json.dumps(report, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
