# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public examples as printed, including material and output contracts."""

import json
from pathlib import Path
import re

from mpi4py import MPI
import pytest

from agentfem import cli, results


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="serial first-use examples")


def _snippet(path, heading):
    section = (ROOT / path).read_text(encoding="utf-8").split("## " + heading, 1)[1]
    return re.search(r"```python\n(.*?)```", section, re.S).group(1).strip()


def test_readme_beam_matches_installed_template(tmp_path, capsys):
    beam = tmp_path / "beam"
    assert cli.main(["init", str(beam), "--template", "static-solid"]) == 0
    capsys.readouterr()

    def displacement():
        assert cli.main(["run", "--project", str(beam), "--json"]) == 0
        run = json.loads(capsys.readouterr().out)
        assert run["status"] == "completed" and run["structured_result"]
        summary = run["result_summary"]
        assert summary["run_id"] == run["run_id"] and not summary["missing_files"]
        view = Path(summary["recommended_visualization"])
        assert view.is_file() and view.parent == Path(run["output_directory"])
        values = {q["name"]: q for q in summary["key_quantities"]}
        peak = values["displacement_max_abs"]
        assert peak["unit"] == "m" and peak["value"] > 0
        return peak["value"]

    baseline = displacement()
    snippet = _snippet("README.md", "Run Your First Model")
    (beam / "case.py").write_text(snippet + "\n", encoding="utf-8")
    assert displacement() == pytest.approx(baseline, rel=1e-10, abs=1e-14)


def test_axisymmetric_guide_and_card_give_lame_inner_wall_displacement():
    guide = "docs/guide/solid_mechanics.md"
    snippet = _snippet(guide, "Axisymmetric solids")
    card = ROOT / "src/agentfem/knowledge/cards/axisymmetric_solid.json"
    assert snippet == json.loads(card.read_text(encoding="utf-8"))["usage"]["minimal_example"]
    namespace = {}
    exec(compile(snippet, guide, "exec"), namespace)
    assert namespace["result"].status == "completed"
    radial, axial = results.probe(namespace["u"], at=(1.0, 0.1))
    # Lamé plane strain at r=a: u_r = p*a*(1+nu)/E * (b²+(1-2nu)*a²)/(b²-a²).
    expected = 10.0 * 1.3 / 1000.0 * (4.0 + 0.4) / 3.0
    assert radial == pytest.approx(expected, rel=2e-3)
    assert axial == pytest.approx(0.0, abs=1e-12)
