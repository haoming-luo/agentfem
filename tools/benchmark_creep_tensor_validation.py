# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Paired isolated-install probe; never fit or change material parameters."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import time

import agentfem
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--role", required=True)
parser.add_argument("--samples", type=int, default=3)
args = parser.parse_args()
make = runpy.run_path(str(args.checkout / "tests/test_creep_prescribed_trial.py"))["make_step"]


def fingerprint(step):
    arrays = dict(step.state.snapshot(), displacement=step.solution.x.array,
                  stress=step.state.stress.values, tangent=step.state.tangent.values)
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        data = np.ascontiguousarray(value)
        digest.update(json.dumps([key, data.shape, data.dtype.str]).encode())
        digest.update(data.tobytes())
    energy = json.dumps([frame.as_dict() for frame in step.energy_history],
                        sort_keys=True, allow_nan=False).encode()
    return {"state_sha256": digest.hexdigest(), "energy_sha256": hashlib.sha256(energy).hexdigest(),
            "accepted_time": step.accepted_time, "accepted_increments": len(step.accepted_increments)}


make("joint", cells=(4, 4, 4)).solve()
records = []
for _ in range(args.samples):
    step = make("joint", cells=(4, 4, 4))
    start = time.perf_counter()
    step.solve()
    elapsed = time.perf_counter() - start
    records.append({"solve_seconds": elapsed, **fingerprint(step)})
payload = {"role": args.role, "installed_source": agentfem.__file__,
           "fixture": "64 Hex8, joint Norton/J2, 8 increments, fresh state per sample",
           "warmup_solves": 1, "records": records}
args.output.write_text(json.dumps(payload, indent=2)+"\n")
print(json.dumps(payload))
