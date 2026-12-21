# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the installed wall model in a fresh ledger, then add two samples and retry."""
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from agentfem import campaigns, datasets


def exercise(root):
    # A module-level callable is importable by spawned workers on every platform.
    wall = import_module("agentfem.templates.heat-campaign.case")
    space = campaigns.ParameterSpace.create(
        campaigns.RealParameter("hot_temperature", 350., 450., unit="K"))
    study = campaigns.create(
        name="wall", parameter_space=space, evaluate=wall.evaluate,
        outputs=(datasets.Quantity("temperature_maximum", unit="K"),))
    samples = [{"hot_temperature": float(v)} for v in range(360, 450, 10)]
    runs = []
    for n, reuse, parallel in [(7, 0, True), (9, 7, True), (9, 9, True), (9, 0, False)]:
        plan = campaigns.explicit(space, samples[:n])
        started = perf_counter()
        report = study.run(plan, policy=campaigns.local_processes() if parallel else None,
                           output_directory=root if parallel else None)
        elapsed = perf_counter() - started
        if report.completed != n or sum(r.reused for r in report.records) != reuse:
            raise ValueError(f"Unexpected completion or reuse at {n} samples: {report.execution}")
        values = [r.outcome.outputs["temperature_maximum"] for r in report.records]
        np.testing.assert_allclose(values, [p["hot_temperature"] for p in samples[:n]],
                                   rtol=0, atol=1.e-8)
        if parallel and report.execution["effective_workers"] > n - reuse:
            raise ValueError("Allocated more workers than pending samples")
        runs.append({"n": n, "reused": reuse, "seconds": elapsed,
                     "temperatures_K": values, "execution": report.execution})
    reference = runs[-1]["temperatures_K"]
    for row in runs[:-1]:
        np.testing.assert_allclose(row["temperatures_K"], reference[:row["n"]],
                                   rtol=1.e-12, atol=1.e-12)
    return runs


if __name__ == "__main__":
    with TemporaryDirectory(prefix="agentfem-wall-") as folder:
        print(json.dumps(exercise(Path(folder)), allow_nan=False))
