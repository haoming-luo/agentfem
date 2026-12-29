# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, serial thread-policy comparison. Use an explicit reviewed project, not user inputs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import shutil

from agentfem._handoff_ssh import Target
from agentfem.provenance import verify_manifest

HERE = Path(__file__).resolve().parent
catalog = runpy.run_path(str(HERE / "audit_installed.py"))
compare = runpy.run_path(str(HERE / "compare_installed.py"))["compare"]


def measure(target, work, name, options, timeout, repeats=1):
    examples, reviewed, ignore = catalog["reviewed_projects"]()
    if name not in reviewed or len(options) < 2 or len(options) != len(set(options)):
        raise ValueError("Choose a reviewed example and distinct thread settings")
    if repeats < 1:
        raise ValueError("Expected at least one measurement per policy")
    if any(n < 0 for n in options):
        raise ValueError("Use 0 for inherited settings or a positive count")
    work.mkdir(parents=True)
    assets = catalog["project_inputs"](examples / name)
    baseline = None
    verified = set()
    lock = None
    # Alternate the order to avoid always charging the first policy for warmup.
    order = [(i, n) for i in range(repeats) for n in (options[::-1] if i % 2 else options)]
    for i, n in order:
        profile = f"threads-{n}" if n else "inherited"
        key = f"{profile}-{i + 1}" if repeats > 1 else profile
        folder = work / key / name
        shutil.copytree(examples / name, folder, ignore=ignore)
        client = replace(target, threads=n or None)
        if lock is None:
            check = client.check(folder, assets=assets)
            if check["preflight"] != "passed":
                raise ValueError(check)
            lock = check["runtime_lock"]
            print(json.dumps({"runtime": lock, "capacity": check["capacity"]}), flush=True)
        if client.preview(folder, {key: []}, assets=assets)["new_runs"] != 1:
            raise ValueError("Use a fresh measurement directory")
        receipt = client.submit(folder, key, assets=assets, timeout=timeout, lock=lock)
        measurement = {"profile": profile, "repeat": i + 1, "run": receipt["run_id"],
                       "digest": receipt["digest"]}
        try:
            returned = client.fetch(receipt, folder / "outputs", wait=timeout + 30)
        except RuntimeError:
            state = client.status(receipt)
            if state["status"] != "timed_out":
                raise
            print(json.dumps({**measurement, "status": "timed_out",
                              "resources": state["resources"]}), flush=True)
            continue
        seal = verify_manifest(returned / "result.json")
        if not seal.verified:
            raise ValueError("Unverified thread comparison")
        row = {"project": name, "case_sha256": assets["case.py"], "input_sha256": assets,
               "verified": True, "scope": "full"}
        count = None
        if baseline is not None:
            count = len(compare(baseline, work / key, [row])[name])
        else:
            baseline = work / key
        verified.add(profile)
        print(json.dumps({**measurement, "status": "completed", "comparisons": count,
                          "resources": client.status(receipt)["resources"]}), flush=True)
    if len(verified) < 2:
        raise ValueError("Need two completed policies for a numerical comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias")
    p.add_argument("python")
    p.add_argument("target_root")
    p.add_argument("work", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--project", required=True)
    p.add_argument("--threads", type=int, nargs="+", required=True, help="0 to inherit the server environment")
    p.add_argument("--timeout", type=float, required=True, help="Per-solve seconds")
    p.add_argument("--repeats", type=int, default=1, help="Alternate order each round")
    a = p.parse_args()
    measure(Target(a.alias, a.python, a.target_root, a.config), a.work.resolve(),
            a.project, a.threads, a.timeout, a.repeats)
