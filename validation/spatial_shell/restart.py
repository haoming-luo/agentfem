# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Load the installed example's peak, then compare every accepted withdrawal frame."""

import json
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from agentfem import results
from check_runs import fields


def replay(root):
    case = run_path(str(root.parents[1] / "case.py"))
    model, shell = case["build"]()
    shell.load(root / "restart/peak.json", path_identity="offset-press")
    assert shell.accepted_time == 1.0
    draw = case["forming_step"](model, shell)
    first = shell.accepted_increment + 1
    _, time, original = fields(root)
    reference = [json.loads(line) for line in (root / "tools/history.jsonl").read_text().splitlines()]
    with TemporaryDirectory() as directory:
        path = Path(directory)
        result = results.SimulationResult("restarted withdrawal")
        with results.AcceptedFields.shell_series(
            result,
            path / "results.xdmf",
            length_unit="mm",
            section_fields={"equivalent_plastic_strain": range(1, 6)},
        ) as frames:
            draw.solve(accepted=frames.with_tools(draw, path / "tools", result=result))
        _, ts, rows = fields(path, published=False)
        data = [json.loads(x) for x in (path / "tools/history.jsonl").read_text().splitlines()]
    np.testing.assert_allclose(ts, time[first:], atol=1.0e-13, rtol=0.0)
    assert len(data) == len(rows) == len(time) - first
    error = {}

    def check(key, current, expected):
        value = np.linalg.norm(np.asarray(current) - expected) / max(1.0, np.linalg.norm(expected))
        error[key] = max(error.get(key, 0.0), float(value))
        assert value <= 1.0e-6, (key, value)

    for i, (row, snap) in enumerate(zip(data, rows), first):
        assert row["increment"] == i
        for key, val in snap.items():
            check(key, val, original[i][key])
        for name, tool in row["tools"].items():
            expected = reference[i]["tools"][name]
            for key in (
                "work",
                "translation",
                "friction_dissipation",
                "separation_release",
                "max_pressure",
            ):
                check(key, tool[key], expected[key])
            for key in ("force", "moment"):
                check(key, tool["resultant"][key], expected["resultant"][key])
    print(json.dumps(dict(first=first, frames=len(rows), maximum=error)))


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
