# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One fresh-process sample of the installed form pack, excluding Python imports and solves."""
import argparse
import hashlib
import json
from time import perf_counter

from agentfem.backends import _compiled_forms as forms


def measure(operation):
    manifest = (forms.directory() / "manifest.json").read_bytes()
    record = json.loads(manifest)
    keys = record["forms"]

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
        "first_seconds": run(),
        "repeat_seconds": run(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["inventory", "doctor", "bind"])
    print(json.dumps(measure(parser.parse_args().operation)))
