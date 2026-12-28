# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Numerical claims and operational success are different conditions."""
import json

import pytest

from agentfem import cli


@pytest.mark.parametrize("mode,expected", [
    ("passed", 0), ("failed", 3), ("inconclusive", 3),
    ("missing", 3), ("runtime", 3), ("unpublished", 3),
])
def test_run_requires_scientific_claims(tmp_path, capsys, mode, expected):
    (tmp_path/"agentfem.toml").write_text("[project]\nname='gate'\nentrypoint='case.py'\n")
    (tmp_path/"case.py").write_text(f"""
from agentfem import project, results, verification
mode = {mode!r}
run = project.current_run()
out = results.SimulationResult("single")
out.add_quantity("peak", 2., unit="Pa")
if mode != 'missing':
    claim = verification.VerificationClaim.compare(
        name='peak', observable='peak', actual=2., expected=3. if mode=='failed' else 2.,
        reference='test', applicable=mode!='inconclusive',
        kind='runtime' if mode=='runtime' else 'verification')
    out.add_verification(verification.report(claim))
if mode != 'unpublished':
    run.publish(out)
""")
    args = ["run", "--project", str(tmp_path), "--json"]
    assert cli.main([*args, "--run-id", "strict", "--require-verified"]) == expected
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "completed"
    gate = record["verification_gate"]
    assert gate["passed"] is (expected == 0)
    if expected:
        assert gate["code"] == "AFM-RUN-UNVERIFIED"
    if mode in ("failed", "inconclusive"):
        assert gate["unresolved"] == ["peak"]
        assert cli.main([*args, "--run-id", "default"]) == 0
        assert "verification_gate" not in json.loads(capsys.readouterr().out)
