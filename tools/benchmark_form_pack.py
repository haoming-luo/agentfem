# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure trusted installed form packs. Excludes Python startup, copying and solves."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

from agentfem.backends import _compiled_forms as forms


def measure(operation):
    root = forms.directory()
    manifest = (root / "manifest.json").read_bytes()
    record = json.loads(manifest)
    keys = record["forms"]
    binaries = list(root.glob("*" + record["runtime"]["extension"]))

    def run():
        start = perf_counter()
        if operation == "bind":
            for key in keys:
                forms._load(key)
        else:
            forms.probe(load=operation == "doctor")
        return perf_counter() - start

    return {
        "operation": operation,
        "runtime": forms.identity(),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "kernels": len(keys),
        "modules": len(binaries),
        "binary_bytes": sum(p.stat().st_size for p in binaries),
        "first_seconds": run(),
        "repeat_seconds": run(),
    }


def compare(operation, reference):
    """Alternate fresh paths and subprocesses, sharing one installed Python runtime."""
    candidate = forms.directory()
    inventories = [json.loads((p / "manifest.json").read_bytes()) for p in (reference, candidate)]
    if (inventories[0]["groups"] != inventories[1]["groups"]
            or inventories[0]["forms"].keys() != inventories[1]["forms"].keys()):
        raise ValueError("Different physical coverage. Use matched form packs.")
    pairs = {"reference": [], "candidate": []}
    for i in range(5):
        order = [("reference", reference), ("candidate", candidate)]
        for label, root in (order if i % 2 == 0 else reversed(order)):
            # The parent deletes the copy after the worker exits and releases Windows DLLs.
            with tempfile.TemporaryDirectory() as stage:
                copy = shutil.copytree(root, Path(stage) / "forms-v1")
                sample = subprocess.check_output([
                    sys.executable, "-I", str(Path(__file__).resolve()), operation, "--worker", str(copy)])
                pairs[label].append(json.loads(sample))
    medians = {name: median(s["first_seconds"] for s in samples) for name, samples in pairs.items()}
    byte_ratio = pairs["candidate"][0]["binary_bytes"] / pairs["reference"][0]["binary_bytes"]
    return {"samples": pairs, "median_seconds": medians, "binary_byte_ratio": byte_ratio,
            "time_ratio": medians["candidate"] / medians["reference"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["inventory", "doctor", "bind"])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--compare", type=Path, help="Trusted reference forms-v1 directory (executes native code)")
    source.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(args.operation, args.compare)))
    elif args.worker:
        with patch.object(forms, "directory", return_value=args.worker):
            print(json.dumps(measure(args.operation)))
    else:
        print(json.dumps(measure(args.operation)))
