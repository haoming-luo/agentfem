# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Numerical claims and operational success are different conditions."""
import json

import pytest

from agentfem import cli


@pytest.mark.parametrize("mode,expected", [
    ("passed", 0), ("failed", 3), ("inconclusive", 3),
    ("missing", 3), ("runtime", 3), ("unpublished", 3),
    ("result-failed", 3), ("result-paused", 3), ("lost-file", 3),
    ("duplicate", 3), ("validation", 0),
])
def test_run_requires_scientific_claims(tmp_path, capsys, mode, expected):
    (tmp_path/"agentfem.toml").write_text("[project]\nname='gate'\nentrypoint='case.py'\n")
    (tmp_path/"case.py").write_text(f"""
from agentfem import project, results, verification
mode = {mode!r}
run = project.current_run()
out = results.SimulationResult("single")
if mode.startswith("result-"):
    out.status = mode.split("-")[1]
if mode == "lost-file":
    target = run.artifact("response.csv")
    target.write_text("2")
    out.add_artifact("response", target, required=True)
out.add_quantity("peak", 2., unit="Pa")
if mode != 'missing':
    claim = verification.VerificationClaim.compare(
        name='peak', observable='peak', actual=2., expected=3. if mode=='failed' else 2.,
        reference='test', applicable=mode!='inconclusive',
        kind=mode if mode in ('runtime', 'validation') else 'verification')
    out.add_verification(verification.report(claim, claim) if mode == 'duplicate'
                         else verification.report(claim))
if mode != 'unpublished':
    run.publish(out)
if mode == "lost-file":
    target.unlink()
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
    if mode.startswith("result-"):
        assert gate["result_status"] == mode.split("-")[1]
    if mode == "lost-file":
        assert gate["integrity"] == "modified"
    if mode == "duplicate":
        assert gate["duplicate_claims"] == ["peak"]
    if mode == "passed":
        assert cli.main([*args, "--run-id", "named", "--require-claim", "peak"]) == 0
        assert json.loads(capsys.readouterr().out)["verification_gate"]["passed"]
        assert cli.main([*args, "--run-id", "incomplete", "--require-claim", "peak",
                         "--require-claim", "flux"]) == 3
        assert json.loads(capsys.readouterr().out)["verification_gate"]["missing_claims"] == ["flux"]


def test_strict_run_cannot_inherit_an_earlier_verified_result(tmp_path, capsys):
    (tmp_path/"agentfem.toml").write_text("[project]\nname='gate'\nentrypoint='case.py'\n")
    case = tmp_path/"case.py"
    case.write_text("""
from agentfem import project, results, verification
out = results.SimulationResult("first")
out.add_quantity("peak", 2.)
out.add_verification(verification.report(verification.VerificationClaim.compare(
    name="peak", observable="peak", actual=2., expected=2., reference="analytic")))
project.current_run().publish(out)
""")
    args = ["run", "--project", str(tmp_path), "--run-id", "used", "--json"]
    assert cli.main(args) == 0
    capsys.readouterr()
    before = {p: p.read_bytes() for p in (tmp_path/"outputs").rglob("*") if p.is_file()}
    case.write_text("raise AssertionError('must not run')\n")
    for option in (["--require-claim", "peak"], ["--require-verified"]):
        assert cli.main([*args, *option]) == 3
        gate = json.loads(capsys.readouterr().out)["verification_gate"]
        assert gate == {"passed": False, "code": "AFM-RUN-REUSED"}
    assert before and all(p.read_bytes() == data for p, data in before.items())
