# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Task discovery is installed, deterministic and independent of numerical imports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from agentfem import cli
from agentfem._task_discovery import task_record


@pytest.mark.parametrize("task,words", [
    ("custom-weak-form", ("自定义弱式", "custom PDE", "UFL")),
    ("missing-forms", ("缺失算子", "missing kernels", "AFM-FORM-UNSUPPORTED")),
    ("mixed-scalars", ("混合场", "mixed fields")),
    ("vector-scalar", ("矢量标量耦合", "vector scalar")),
    ("mixed-transient", ("混合场瞬态", "mixed transient")),
    ("verify", ("验证结果", "verify")),
    ("read-frames", ("xdmf", "回读结果")),
    ("scalar-elliptic", ("泊松方程", "helmholtz")),
    ("scalar-transport", ("对流扩散", "反应扩散", "burgers")),
    ("scalar-wave", ("波动方程", "wave", "newmark", "二阶瞬态", "damped wave")),
    ("mixed-flow", ("斯托克斯", "navier-stokes", "pressure gauge", "压力参考点")),
    ("split-biharmonic", ("双调和", "biharmonic", "四阶方程")),
    ("static-reaction", ("线弹性", "linear elasticity")),
    ("nonlinear-transient", ("瞬态非线性", "nonlinear transient")),
    ("modal", ("固有频率", "modal")), ("point-history", ("端点位移随时间", "point")),
    ("load-path", ("载荷—位移曲线", "load displacement")),
    ("mesh-input", ("网格", "mesh import")), ("standard-output", ("云图", "output")),
    ("solver-options", ("求解器", "newton")),
    ("gpu-execution", ("GPU 加速", "GPU 求解器", "cuDSS", "CUDA", "GPU solver")),
    ("static-reaction", ("提取支座反力", "fixed reaction")),
    ("steady-heat", ("对流换热", "steady heat")),
    ("mixed-heat", ("混合高阶导热", "mixed quadratic conduction")),
    ("crack-integrals", ("裂尖应力强度因子", "J integral")),
    ("modal-band", ("分频段模态", "hex20")),
    ("wet-modes", ("环腔声固耦合", "wet modes")),
    ("restart", ("中断后怎么续跑", "checkpoint")),
    ("mass-sensitivity", ("板料损伤起点", "质量缩放", "damage onset", "mass scaling")),
])
def test_task_aliases_and_exact_ids(task, words):
    for word in words:
        assert task_record(word)["matches"][0]["id"] == task
        assert task_record(word) == task_record(word)
    exact = task_record("task:"+task)
    assert exact["matches"][0]["id"] == task
    assert exact["execution_checked"] is False
    assert "/Users/" not in json.dumps(exact)


def test_gpu_guidance_offers_policy_without_a_device_or_a_solve():
    record = task_record("cuDSS")
    assert not record["execution_checked"] and not record["case_executed"]
    task = record["matches"][0]
    assert "doctor --gpu --json" in task["prerequisites"]
    assert "gpu_probes" in task["prerequisites"]
    scope = {}
    exec(task["snippet"], scope)
    assert scope["policy"].linear_solver.factor_solver_type == "nvidia_cudss"


def test_wave_restart_guidance_distinguishes_study_and_weak_form_options():
    matches = task_record("二阶瞬态怎么断点续算")["matches"]
    assert [m["id"] for m in matches] == ["scalar-wave", "restart"]
    for item in matches:
        text = item["prerequisites"] + item["limitations"]
        assert "checkpoint_policy=policy" in text and "identity=" in text
        assert "agentfem.time.input_update" in item["entrypoints"]
    assert "checkpoint=policy" in matches[1]["prerequisites"]


def test_task_query_does_not_mix_up_checkpoint_and_point(capsys):
    assert [t["id"] for t in task_record("checkpoint")["matches"]] == ["restart"]
    assert not task_record("newtonian")["matches"]
    assert cli.main(["capabilities", "--task", "支座反力"]) == 0
    answer = capsys.readouterr().out
    assert "--template static-results" in answer and "def main(" not in answer


def test_unknown_search_is_not_unsupported_capability(capsys):
    record = task_record("no-such-scientific-term-xyz")
    assert record['status'] == 'unmatched' and not record['matches']
    assert cli.main(['capabilities', '--task', 'task:no-such-id', '--json']) == 2
    assert json.loads(capsys.readouterr().out)['error']['message']


@pytest.mark.parametrize("encoding", ["cp1252", "gbk"])
def test_bilingual_json_in_legacy_windows_pipes(encoding):
    result = subprocess.run(
        [sys.executable, "-m", "agentfem._cli_entry", "capabilities", "--task", "缺失算子", "--json"],
        capture_output=True, timeout=20, check=True,
        env={**os.environ, "PYTHONIOENCODING": encoding, "AGENTFEM_TELEMETRY": "off",
             "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1])})
    record = json.loads(result.stdout)
    assert record["query"] == "缺失算子" and record["matches"][0]["id"] == "missing-forms"


@pytest.mark.parametrize("query, expected", [
    ("GPU", "gpu-execution"),
    ("载荷—位移曲线", "load-path"), ("质量缩放", "mass-sensitivity")])
def test_fresh_task_query_does_not_import_numerics_or_execute_case(tmp_path, query, expected):
    (tmp_path/'case.py').write_text('raise AssertionError("case must not execute")')
    source = '''
import importlib.abc, sys
class Deny(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'dolfinx','mpi4py','petsc4py','torch','nvmath'}: raise AssertionError(fullname)
sys.meta_path.insert(0,Deny())
from agentfem.cli import main
raise SystemExit(main(['capabilities','--task',sys.argv[1],'--json']))
'''
    package = Path(cli.__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-c', source, query], cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(package), 'AGENTFEM_TELEMETRY': 'off'},
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout+result.stderr
    assert json.loads(result.stdout)['matches'][0]['id'] == expected
