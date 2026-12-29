# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Interrupt an actual SFTP file and resume an existing verified job, with zero solves."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
import shutil
import subprocess
from unittest.mock import patch

from agentfem._handoff_ssh import Target
from agentfem.provenance import verify_manifest


def exercise(target, request, project, assets, damage=False):
    receipt = target.submit(project, request, assets=assets, max_new_runs=0)
    root = project / "outputs"
    record = root / receipt["run_id"]
    if root.exists():
        raise ValueError("Use a fresh destination")
    run = subprocess.run
    batches = []

    def inspect(command, **kwargs):
        if command[0] != "sftp":
            return run(command, **kwargs)
        batches.append(kwargs["input"].decode("utf-8").splitlines())
        if len(batches) == 1:
            # Break our own test client during the H5, not after a file boundary.
            lines = [line for line in batches[0] if line.endswith('.h5"')]
            if len(lines) != 1:
                raise ValueError("Expected one large HDF5")
            kwargs["input"] = (lines[0] + "\n").encode()
            try:
                run(["sftp", "-l", "8192", *command[1:]], timeout=4, **kwargs)
            except subprocess.TimeoutExpired as exc:
                raise ConnectionError("cut during HDF5") from exc
            raise ValueError("Use a result larger than four MiB")
        return run(command, **kwargs)

    with patch.object(subprocess, "run", inspect):
        try:
            target.fetch(receipt, root)
        except ConnectionError as error:
            if str(error) != "cut during HDF5":
                raise
        else:
            raise ValueError("Unexpected success on interruption")
        saved, = root.glob(".transfer-*/*")
        size = saved.stat().st_size
        if not size or record.exists():
            raise ValueError("Expected a private, nonempty fragment")
        if damage:
            with saved.open("r+b") as stream:
                stream.write(b"!" * 8)
        plan = target.preview(project, {request: []}, assets=assets)
        recovered = plan["recoverable_bytes"][request]
        remaining = plan["download_bytes"][request]
        total = plan["verified_result_bytes"]
        if recovered != (0 if damage else size) or total != recovered + remaining or plan["new_runs"]:
            raise ValueError("Wrong recovery or new run count")
        try:
            replace(target, max_download_bytes=remaining - 1).fetch(receipt, root)
        except ValueError as error:
            if "AFM-HANDOFF-BUDGET" not in str(error):
                raise
        else:
            raise ValueError("Transfer over budget")
        returned = replace(target, max_download_bytes=remaining).fetch(receipt, root)
    if len(batches) != 2 or sum(line.startswith("reget ") for line in batches[1]) != int(not damage):
        raise ValueError("Unexpected SFTP operations")
    if returned != record or not verify_manifest(record / "result.json").verified:
        raise ValueError("Unverified recovery")
    if list(root.glob(".transfer-*")):
        raise ValueError("Stale partial data")
    return dict(run=receipt["run_id"], damaged=damage, retained=size, reused=recovered,
                download_bytes=remaining, total_bytes=total, new_runs=plan["new_runs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "python", "root", "request", "example"):
        parser.add_argument(key)
    parser.add_argument("work", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    target = Target(args.host, args.python, args.root, args.config)
    audit = runpy.run_path(str(Path(__file__).with_name("audit_installed.py")))
    examples, names, ignore = audit["reviewed_projects"]()
    if args.example not in names:
        parser.error("Expected a reviewed standard project")
    for damage in (False, True):
        dest = args.work.resolve() / ("damaged" if damage else "intact") / args.example
        shutil.copytree(examples / args.example, dest, ignore=ignore)
        print(json.dumps(exercise(target, args.request, dest, audit["project_inputs"](dest), damage)),
              flush=True)
