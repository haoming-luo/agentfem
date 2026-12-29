# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect a tagged release or a PR. Only --apply may retry an unassigned Mac."""

import argparse
import json
import re
import subprocess


if __package__:
    from .ci_serial import WORKERS
else:  # Direct execution from a maintainer checkout.
    from ci_serial import WORKERS


REPO = "haoming-luo/agentfem"
CAPACITY = "The job was not acquired by Runner of type hosted even after multiple attempts"
MAC = "Verify the same immutable source on macOS"
PR_MAC = "macOS installed-wheel foundation acceptance"
UNIX_MAC = "native (macos-15)"
UNIX_LINUX = "native (ubuntu-latest)"


def api(path):
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/{path}"], text=True, timeout=40,
    ))


def eligible_job(run, jobs, sha, *, pr=None):
    if not (
        run["head_sha"] == sha and run["status"] == "completed"
        and run["conclusion"] == "failure" and 1 <= run["run_attempt"] <= 2
        and jobs["total_count"] == len(jobs["jobs"])
    ):
        return None
    failed = [j for j in jobs["jobs"] if j["conclusion"] not in ("success", "skipped")]
    status = {j.get("name"): j["conclusion"] for j in jobs["jobs"]}
    if None in status or len(status) != len(jobs["jobs"]):
        return None
    if pr is None:
        if not (run["path"] == ".github/workflows/publish-pypi.yml" and run["event"] == "push"
                and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", run["head_branch"])):
            return None
        targets = {MAC}
        if (status.get("native-unix / " + UNIX_LINUX) == "success"
                and status.get("native-unix / parity") == "skipped"):
            targets.add("native-unix / " + UNIX_MAC)
    else:
        if (run["event"] != "pull_request"
                or [(p["number"], p["head"]["sha"]) for p in run["pull_requests"]] != [(pr, sha)]):
            return None
        if run["path"] == ".github/workflows/unix-conda.yml":
            if status.get(UNIX_LINUX) != "success" or status.get("parity") != "skipped":
                return None
            targets = {UNIX_MAC}
        elif run["path"] == ".github/workflows/test.yml":
            # Only the required status guard can fail when the audit cannot start.
            required = ("Linux solver and MPI", "Portable Linux native distribution",
                        *(f"Serial regression ({g})" for g in WORKERS))
            if (status.get("Verify serial coverage and both platforms") != "skipped"
                    or status.get("fenicsx") != "failure"
                    or any(status.get(name) != "success" for name in required)):
                return None
            failed = [j for j in failed if j["name"] != "fenicsx"]
            targets = {PR_MAC}
        else:
            return None
    if len(failed) != 1:
        return None
    job = failed[0]
    if (job["name"] in targets and job["conclusion"] == "cancelled"
            and job["run_attempt"] == run["run_attempt"] and job["head_sha"] == sha
            and job["runner_id"] == 0 and not job["runner_name"] and job["steps"] == []
            and job["labels"] == ["macos-15"]):
        return job["id"]
    return None


def retry(run_id, sha, *, apply, pr=None):
    path = f"actions/runs/{run_id}"
    run = api(path)
    job = eligible_job(run, api(f"{path}/jobs?per_page=100"), sha, pr=pr)
    if not job:
        raise SystemExit("No isolated unassigned macOS job. No retry.")
    annotations = api(f"check-runs/{job}/annotations")
    failures = [a["message"] for a in annotations if a["annotation_level"] == "failure"]
    if failures != [CAPACITY]:
        raise SystemExit("Missing unambiguous hosted-runner capacity evidence. No retry.")
    print(json.dumps({"run": run_id, "attempt": run["run_attempt"], "sha": sha,
                      "job": job, "reason": CAPACITY, "apply": apply}), flush=True)
    if apply:
        current = api(path)
        if pr is None:
            if api(f"commits/{run['head_branch']}")["sha"] != sha:
                raise SystemExit("The tag changed. No retry.")
        else:
            pull = api(f"pulls/{pr}")
            if (pull["state"] != "open" or pull["head"]["sha"] != sha
                    or pull["head"]["repo"]["full_name"] != REPO):
                raise SystemExit("The pull request changed. No retry.")
        if (current["run_attempt"] != run["run_attempt"] or current["status"] != "completed"
                or current["conclusion"] != "failure" or current["head_sha"] != sha):
            raise SystemExit("The run changed. No retry.")
        subprocess.run(["gh", "run", "rerun", str(run_id), "--repo", REPO, "--job", str(job)],
                       timeout=45, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int)
    parser.add_argument("sha", help="Expected full commit")
    parser.add_argument("--pr", type=int, help="Inspect only the specified open pull request's Test or Unix Conda run")
    parser.add_argument("--apply", action="store_true",
                        help="Retry only the job and dependants. Tagged release retries can publish.")
    args = parser.parse_args()
    retry(args.run_id, args.sha, apply=args.apply, pr=args.pr)
