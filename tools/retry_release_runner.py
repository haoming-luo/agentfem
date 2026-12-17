# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect one tagged release. Only --apply may retry a Mac that never started."""

import argparse
import json
import re
import subprocess


REPO = "haoming-luo/agentfem"
CAPACITY = "The job was not acquired by Runner of type hosted even after multiple attempts"
MAC = "Verify the same immutable source on macOS"


def api(path):
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/{path}"], text=True, timeout=40,
    ))


def eligible_job(run, jobs, sha):
    if not (
        run["path"] == ".github/workflows/publish-pypi.yml"
        and run["event"] == "push"
        and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", run["head_branch"])
        and run["head_sha"] == sha and run["status"] == "completed"
        and run["conclusion"] == "failure" and 1 <= run["run_attempt"] <= 2
        and jobs["total_count"] == len(jobs["jobs"])
    ):
        return None
    failed = [j for j in jobs["jobs"] if j["conclusion"] not in ("success", "skipped")]
    if len(failed) != 1:
        return None
    job = failed[0]
    if (job["name"] == MAC and job["conclusion"] == "cancelled"
            and job["run_attempt"] == run["run_attempt"] and job["head_sha"] == sha
            and job["runner_id"] == 0 and not job["runner_name"] and job["steps"] == []
            and job["labels"] == ["macos-15"]):
        return job["id"]
    return None


def retry(run_id, sha, *, apply):
    path = f"actions/runs/{run_id}"
    run = api(path)
    job = eligible_job(run, api(f"{path}/jobs?per_page=100"), sha)
    if not job:
        raise SystemExit("No isolated unassigned macOS release job. No retry.")
    annotations = api(f"check-runs/{job}/annotations")
    failures = [a["message"] for a in annotations if a["annotation_level"] == "failure"]
    if failures != [CAPACITY]:
        raise SystemExit("Missing unambiguous hosted-runner capacity evidence. No retry.")
    print(json.dumps({"run": run_id, "attempt": run["run_attempt"], "sha": sha,
                      "job": job, "reason": CAPACITY, "apply": apply}), flush=True)
    if apply:
        current = api(path)
        tag = api(f"commits/{run['head_branch']}")
        if (current["run_attempt"] != run["run_attempt"] or current["status"] != "completed"
                or current["conclusion"] != "failure" or current["head_sha"] != sha
                or tag["sha"] != sha):
            raise SystemExit("The run or tag changed. No retry.")
        subprocess.run(["gh", "run", "rerun", str(run_id), "--repo", REPO, "--job", str(job)],
                       timeout=45, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int)
    parser.add_argument("sha", help="Expected full release commit")
    parser.add_argument("--apply", action="store_true",
                        help="Retry the job and dependants, including publication if all checks pass")
    args = parser.parse_args()
    retry(args.run_id, args.sha, apply=args.apply)
