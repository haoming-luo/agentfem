# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Retrieve just one remote draw-bend station; compare a local continuation to a full run."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import shutil

import numpy as np

from agentfem._handoff_ssh import Target
from agentfem.provenance import verify_manifest

HERE = Path(__file__).parent
audit = runpy.run_path(str(HERE / "audit_installed.py"))
support = runpy.run_path(str(HERE / "check_project_handoff.py"))
cli, require = support["cli"], support["require"]


def profile(project):
    manifest, = (project / "outputs").glob("*/result.json")
    require(verify_manifest(manifest).verified, "Unverified release")
    points = np.loadtxt(manifest.parent / "forming/released-profile.csv", skiprows=1, delimiter=",")
    require(points.shape == (702, 4) and np.isfinite(points).all(), "Incomplete profile")
    return points


def compare(reference, project):
    report = runpy.run_path(str(HERE / "compare_stations.py"))["report"]
    result = report(reference, project, [577, 578], first_returned=569, check_fields=True)
    require(result["identical_suffix"], "Changed output schedule after restart")
    left, right = profile(reference), profile(project)
    np.testing.assert_array_equal(left[:, :2], right[:, :2])
    np.testing.assert_allclose(left, right, rtol=1.e-9, atol=1.e-8)
    return dict(**result, max_profile_error_mm=float(np.max(np.abs(left - right))))


def exercise(target, request, reference, work):
    examples, names, ignore = audit["reviewed_projects"]()
    name = "numisheet93_draw_bend"
    project = work / name
    require(name in names, "Unreviewed example")
    shutil.copytree(examples / name, project, ignore=ignore)
    files = audit["project_inputs"](project)
    require(files == audit["project_inputs"](reference), "Reference inputs changed")
    receipt = target.submit(project, request, assets=files, max_new_runs=0)
    selection = work / "selected"
    key = "checkpoint_stroke-69"
    state = target.fetch_checkpoint(receipt, selection, artifact=key)
    payloads = [p for p in selection.rglob("*") if p.is_file()]
    require(len(payloads) == 6 and state.name == "shell.json"
            and sum(p.suffix == ".npz" for p in payloads) == 5, "Unexpected transfer inventory")
    cached = replace(target, max_download_bytes=0)
    require(cached.fetch_checkpoint(receipt, selection, artifact=key) == state, "Cache miss")
    cli(work, "run", "--project", str(project), "--json", "--", "--resume", str(state), timeout=300)
    record, = (project / "outputs").glob("*/result.json")
    cli(work, "verify", str(record), "--json")
    return dict(remote=receipt["run_id"], resumed=record.parent.name,
                selected_bytes=sum(p.stat().st_size for p in payloads), case_sha256=files["case.py"],
                **compare(reference, project))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("host", "python", "root", "request"):
        parser.add_argument(arg)
    parser.add_argument("reference", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    server = Target(args.host, args.python, args.root, args.config, threads=args.threads)
    print(json.dumps(exercise(server, args.request, args.reference.resolve(), args.work.resolve()),
                     allow_nan=False))
