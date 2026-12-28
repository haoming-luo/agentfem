# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Schedule whole pytest files by cost and verify the exact discovery union."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


WORKERS = ("first", "second", "third", "fourth")
GROUPS = (*WORKERS, "solver")
# Approximate the extra installed, MPI and restart work on the solver runner.
SOLVER_SECONDS = 510
SEED = Path(__file__).with_name("ci_serial_seconds.json")


def test_files():
    return sorted(p.as_posix() for p in Path("tests").rglob("*.py")
                  if p.name.startswith("test_") or p.name.endswith("_test.py"))


def estimates(paths, history):
    """Timing hints can change placement but never supply paths to pytest."""
    seed = json.loads(SEED.read_text())
    recent = {}
    if history is not None and history.is_file():
        try:
            data = json.loads(history.read_text())
            if isinstance(data, dict):
                recent = {k: v for k, v in data.items()
                          if type(v) in (float, int) and 0 < v <= 3600}
        except (OSError, ValueError):
            print("Unreadable timing history. Using reviewed estimates.", file=sys.stderr)
    return {path: recent.get(path, seed.get(path, 0.5)) for path in paths}


def distribute(seconds):
    """Longest files first. Preserve default collection order within each job."""
    if len(seconds) < len(GROUPS):
        raise ValueError("Insufficient files for serial groups")
    reserve = min(SOLVER_SECONDS, sum(seconds.values()) / 4)
    totals = dict.fromkeys(GROUPS, 0.0)
    totals["solver"] = reserve
    assignment = {}
    unassigned = set(GROUPS)
    for path in sorted(seconds, key=lambda p: (-seconds[p], p)):
        eligible = unassigned if len(seconds) - len(assignment) == len(unassigned) else GROUPS
        group = min(eligible, key=lambda name: (totals[name], name))
        unassigned.discard(group)
        assignment[path] = group
        totals[group] += seconds[path]
    print("Estimated seconds including solver allowance:", {k: round(v) for k, v in totals.items()})
    return assignment


def group_args(group, assignment):
    if group == "plan":
        return ["--collect-only", "-q"]
    if group not in GROUPS or group not in assignment.values():
        raise ValueError(f"Unknown or empty group {group}")
    return [f"--ignore={path}" for path, owner in assignment.items() if owner != group]


class Manifest:
    def __init__(self):
        self.collected = []
        self.completed = []
        self.skipped = []
        self.collection_skips = []
        self.seconds = Counter()

    def pytest_collectreport(self, report):
        if report.skipped:
            self.collection_skips.append(report.nodeid)

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_runtest_logfinish(self, nodeid):
        self.completed.append(nodeid)

    def pytest_runtest_logreport(self, report):
        self.seconds[report.nodeid.split("::", 1)[0]] += report.duration
        if report.skipped:
            self.skipped.append(report.nodeid)


def identity(dist):
    wheel, = dist.glob("agentfem-*.whl")
    source, = dist.glob("agentfem-*.tar.gz")
    return {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "wheel_sha256": sha256(wheel.read_bytes()).hexdigest(),
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
    }


def schedule_for(directory, candidate):
    schedule = json.loads((directory / "schedule.json").read_text())
    assignment = schedule["assignment"]
    if (schedule["candidate"] != candidate or set(assignment) != set(test_files())
            or set(assignment.values()) != set(GROUPS)):
        raise ValueError("Serial schedule does not match candidate, files or groups")
    return schedule


def audit(directory, candidate):
    schedule = schedule_for(directory, candidate)
    expected = Counter()
    observed = Counter()
    updated = {}
    collection_skips = Counter()
    for group in ("plan", *GROUPS):
        record = json.loads((directory / f"{group}.json").read_text())
        if record["candidate"] != candidate or record["group"] != group:
            raise ValueError(f"Different candidate or group in {group}")
        nodes = Counter(record["nodes"])
        if not nodes or any(count != 1 for count in nodes.values()):
            raise ValueError(f"Empty or duplicate test IDs in {group}")
        if group == "plan":
            expected = nodes
            expected_skips = Counter(record["collection_skips"])
            continue
        files = {node.split("::", 1)[0] for node in nodes}
        if any(schedule["assignment"].get(p) != group for p in files):
            raise ValueError(f"Wrong serial group for one or more files in {group}")
        observed.update(nodes)
        collection_skips.update(record["collection_skips"])
        for path in files:
            # Dampen runner-to-runner fluctuation. Never reuse a test result.
            measured = record["seconds"][path]
            updated[path] = max(0.01, round((schedule["seconds"][path] + measured) / 2, 3))
        print(f"{group}: {len(nodes)} outcomes, {len(record['skipped'])} skipped")
    if collection_skips != expected_skips:
        raise ValueError("Skipped modules differ from default discovery")
    if observed != expected:
        raise ValueError(f"Missing: {list(expected-observed)[:5]}, extra: {list(observed-expected)[:5]}")
    print(f"Verified {len(expected)} distinct serial test outcomes")
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("schedule", "plan", *GROUPS, "audit"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--timings", type=Path)
    args = parser.parse_args()
    candidate = identity(args.dist)
    if args.group == "audit":
        updated = audit(args.directory, candidate)
        if args.timings is not None:
            args.timings.write_text(json.dumps(updated, sort_keys=True) + "\n")
        return 0

    output = args.directory / f"{args.group}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to reuse serial evidence: {output}")
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.group == "schedule":
        seconds = estimates(test_files(), args.timings)
        output.write_text(json.dumps({
            "candidate": candidate, "assignment": distribute(seconds), "seconds": seconds,
        }, sort_keys=True) + "\n")
        return 0

    import pytest

    assignment = schedule_for(args.directory, candidate)["assignment"]
    manifest = Manifest()
    # Show where a quiet runner is spending time while its logs are still live.
    # pytest dumps thread stacks without aborting the test or changing its outcome.
    args_for_pytest = ["--durations=20", "-o", "faulthandler_timeout=240"]
    code = pytest.main([*args_for_pytest, *group_args(args.group, assignment)], plugins=[manifest])
    if code:
        return code
    if args.group != "plan" and Counter(manifest.collected) != Counter(manifest.completed):
        raise RuntimeError("Not every collected test reached a terminal outcome")
    output.write_text(json.dumps({
        "candidate": candidate, "group": args.group, "seconds": manifest.seconds,
        "nodes": manifest.collected, "skipped": manifest.skipped,
        "collection_skips": manifest.collection_skips,
    }) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
