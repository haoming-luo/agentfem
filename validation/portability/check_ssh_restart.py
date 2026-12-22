# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed SSH validation: retrieve a sealed segment and restart in a new job."""
import argparse
import json
from pathlib import Path
import runpy
import shutil

import numpy as np

from agentfem._handoff import stage_checkpoint
from agentfem._handoff_ssh import Target
from agentfem.provenance import verify_manifest

HERE = Path(__file__).parent
fields = runpy.run_path(str(HERE / "compare_installed.py"))["fields"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def segment(target, project, request, assets, arguments, *, status="completed"):
    receipt = target.submit(project, request, assets=assets, arguments=arguments, timeout=120)
    directory = target.fetch(receipt, project / "outputs", wait=135)
    manifest = directory / "result.json"
    require(verify_manifest(manifest).verified, "Unverified segment")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    require(target.status(receipt)["status"] == record["status"] == status, "Wrong status")
    require(record["metadata"]["solve"]["path_complete"] == (status == "completed"),
            "Incomplete path marked complete")
    return directory, record


def frames(folder, reference=None):
    output = {}
    # A restarted XDMF series starts again at frame 0. Pair its coordinates
    # with the corresponding physical frames of the uninterrupted solution.
    anchors = None if reference is None else {
        f"results.xdmf/{i}/points": frame["points"] for i, frame in enumerate(reference)
    }
    for key, value in fields(folder / "results.xdmf", anchors):
        _, frame, field = key.split("/", 2)
        output.setdefault(frame, {})[field] = value
    return list(output.values())


def check_values(reference, candidate):
    require(reference.keys() == candidate.keys(), "Missing quantities")
    errors = {}
    for key, expected in reference.items():
        actual = np.asarray(candidate[key])
        require(actual.shape == np.shape(expected) and np.isfinite(actual).all(),
                f"Invalid {key}")
        np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=1.e-12, err_msg=key)
        errors[key] = float(np.max(np.abs(actual - expected)))
    return max(errors.values())


def compare(baseline, first, last, full, continued):
    control = frames(baseline)
    left = frames(first, control)
    right = frames(last, control[len(left) - 1:])
    times = sorted({i / 8 for i in range(1, 17)} | {.6, 1.4})
    require(len(control) == len(times) and len(left) == 9 and len(right) == 10,
            "Expected the full load path, including both thermal knots")
    # The resumed series deliberately repeats the last accepted state. Verify
    # that join before consuming each physical time exactly once.
    errors = [check_values(left[-1], right[0])]
    for ref, candidate, time in zip(control, left + right[1:], times, strict=True):
        np.testing.assert_allclose(ref["time"], time, rtol=0., atol=1.e-13)
        np.testing.assert_allclose(candidate["Cell/AGE_CELL"], time, rtol=0., atol=1.e-12)
        errors.append(check_values(ref, candidate))

    def histories(record):
        return {item["name"]: item["values"] for item in record["history_records"]
                if item["name"].startswith("sample.") or item["name"] == "temperature"}

    history = histories(full)
    require("sample.P" in history and "temperature" in history, "Missing material history")
    series_error = check_values(history, histories(continued))
    with np.load(baseline / "final.npz", allow_pickle=False) as a, np.load(
            last / "final.npz", allow_pickle=False) as b:
        require(set(a.files) == set(b.files) and "state_0" in a.files, "Missing states")
        keys = [k for k in a.files if a[k].dtype.kind in "fiu"]
        final_error = check_values({k: a[k] for k in keys}, {k: b[k] for k in keys})
        return {"frames": len(control), "field_error": max(errors), "history_error": series_error,
                "state_error": final_error, "state_arrays": len(keys),
                "run_ids": [p.name for p in (baseline, first, last)]}


def exercise(target, root, law, assumption):
    catalog = runpy.run_path(str(HERE / "audit_installed.py"))
    examples, names, ignore = catalog["reviewed_projects"]()
    require("history_material" in names, "Expected reviewed history project")
    project = root / law / "history_material"
    assets = list(catalog["project_inputs"](examples / "history_material"))
    shutil.copytree(examples / "history_material", project, ignore=ignore)
    args = ["--temperature-cycle", "--material", law, "--material-point",
            "--assumption", assumption]
    early = ["--until", "0.5", *args]
    request = law + "-segment"
    first, paused = segment(target, project, request, assets, early, status="partial")
    inventory = target.preview(project, {request: early}, assets=assets)
    require(inventory["partial"] == [request] and not inventory["verified"],
            "An incomplete run can be reused as a completed solve")
    baseline, full = segment(target, project, law + "-baseline", assets, args)
    # Only a verified, declared checkpoint crosses back. Never copy outputs wholesale.
    state = stage_checkpoint(first / "result.json", project, artifact="restart")
    prior = target.submit(project, request, assets=assets, arguments=early, max_new_runs=0)
    selected = target.fetch_checkpoint(prior, root / law / "selected", artifact="restart")
    require(selected.read_bytes() == (first / paused["artifacts"]["restart"]).read_bytes(),
            "Different state in targeted return")
    require(state["assets"] == [state["path"]] and state["bytes"] == selected.stat().st_size,
            "Expected a single registered restart")
    last, continued = segment(target, project, law + "-restart", [*assets, *state["assets"]],
                              ["--restart", state["path"], *args])
    return compare(baseline, first, last, full, continued)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("python")
    parser.add_argument("target_root")
    parser.add_argument("work", type=Path)
    parser.add_argument("--config", type=Path)
    opts = parser.parse_args()
    host = Target(opts.alias, opts.python, opts.target_root, opts.config, threads=1)
    for material, mode in (("damage", "plane_stress"), ("viscoelastic", "plane_strain")):
        print(json.dumps({"material": material, **exercise(host, opts.work.resolve(), material, mode)}),
              flush=True)
