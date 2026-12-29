# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import json
import sys

from agentfem import _doctor_process as doctor


def test_output_is_not_exit():
    code, out, _, timeout = doctor.observe([sys.executable, '-c',
        'import time; print("passed",flush=True); time.sleep(30)'], timeout=.3)
    assert code == 124 and timeout and 'passed' in out


def test_normal_exit_and_nonzero():
    for expected in (0, 2):
        code, _, _, timeout = doctor.observe([sys.executable, '-c', f'raise SystemExit({expected})'])
        assert code == expected and not timeout


def test_timeout_does_not_publish_premature_readiness(monkeypatch, capsys):
    monkeypatch.setattr(doctor, 'observe', lambda *a, **k: (124, '{"solver_ready":true}', '', True))
    assert doctor.main(['doctor', '--json']) == 124
    record = json.loads(capsys.readouterr().out)
    assert not record['solver_ready']
    assert record['error']['code'] == 'AFM-RUNTIME-EXIT-TIMEOUT'


def test_success_records_observed_exit(monkeypatch, capsys):
    monkeypatch.setattr(doctor, 'observe', lambda *a, **k: (0, '{"solver_ready":true}', '', False))
    assert doctor.main(['doctor', '--json']) == 0
    assert json.loads(capsys.readouterr().out)['process_exit_observed']


def test_cold_start_waits_for_the_same_worker_without_relaunch(tmp_path):
    flag = tmp_path / "started"
    command = [sys.executable, "-c",
               f"open({str(flag)!r}, 'x').close(); import time; time.sleep(.35); print('ready')"]
    code, output, _, timed_out = doctor.observe(command, timeout=.2, startup_timeout=3)
    assert (code, output.strip(), timed_out) == (0, "ready", False)


def test_report_cannot_extend_a_stalled_exit(monkeypatch):
    import subprocess
    from unittest.mock import Mock
    import agentfem.mpi_runtime as runtime

    process = Mock()
    process.communicate.side_effect = [subprocess.TimeoutExpired("probe", 30, output=b"report"),
                                       ("report", "")]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: process)
    terminate = Mock()
    monkeypatch.setattr(runtime, "_terminate_process_group", terminate)
    assert doctor.observe(["probe"], startup_timeout=120) == (124, "report", "", True)
    terminate.assert_called_once_with(process, grace=1)
    assert process.communicate.call_count == 2
