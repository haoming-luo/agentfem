# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Record pytest node IDs in fresh processes, then prove exact serial coverage."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def group_args(group):
    if group == "plan":
        return ["--collect-only", "-q"]
    second = sorted(path.as_posix() for path in Path("tests").glob("test_[n-z]*.py"))
    if not second:
        raise ValueError("Missing tests/test_[n-z]*.py")
    if group == "remainder":
        return [f"--ignore={path}" for path in second]
    if group == "n-z":
        return second
    raise ValueError(f"Unknown group {group}")


class Manifest:
    def __init__(self):
        self.collected = []
        self.completed = []
        self.skipped = []

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_runtest_logfinish(self, nodeid):
        self.completed.append(nodeid)

    def pytest_runtest_logreport(self, report):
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


def audit(directory, candidate):
    expected = Counter()
    observed = Counter()
    for group in ("plan", "remainder", "n-z"):
        record = json.loads((directory / f"{group}.json").read_text())
        if record["candidate"] != candidate or record["group"] != group:
            raise ValueError(f"Different candidate or group in {group}")
        nodes = Counter(record["nodes"])
        if not nodes or any(count != 1 for count in nodes.values()):
            raise ValueError(f"Empty or duplicate test IDs in {group}")
        if group == "plan":
            expected = nodes
        else:
            observed.update(nodes)
            print(f"{group}: {len(nodes)} outcomes, {len(record['skipped'])} skipped")
    if observed != expected:
        raise ValueError(f"Missing: {list(expected-observed)[:5]}, extra: {list(observed-expected)[:5]}")
    print(f"Verified {len(expected)} distinct serial test outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("plan", "remainder", "n-z", "audit"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    args = parser.parse_args()
    candidate = identity(args.dist)
    if args.group == "audit":
        audit(args.directory, candidate)
        return 0

    output = args.directory / f"{args.group}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to reuse serial evidence: {output}")

    import pytest

    manifest = Manifest()
    code = pytest.main(["--durations=20", *group_args(args.group)], plugins=[manifest])
    if code:
        return code
    if args.group != "plan" and Counter(manifest.collected) != Counter(manifest.completed):
        raise RuntimeError("Not every collected test reached a terminal outcome")
    args.directory.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "candidate": candidate, "group": args.group,
        "nodes": manifest.collected, "skipped": manifest.skipped,
    }) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
