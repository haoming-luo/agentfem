# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""The optional experiment runner keeps failure evidence and owns its child."""

import json
import os
from pathlib import Path
import runpy
import sys

import pytest

run_bounded = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "tools/confirm_thermal_creep_scale.py"))["run_bounded"]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX resource sampler")


def test_scale_child_success_and_failure_are_retained(tmp_path):
    output = tmp_path / "child"
    kwargs = dict(directory=tmp_path, environment=dict(os.environ), output=output,
                  timeout=3., memory_bytes=1024**3)
    report = run_bounded([sys.executable, "-c", "print('accepted')"], **kwargs)
    assert report["returncode"] == 0 and report["stop"] is None
    assert output.with_suffix(".log").read_text().strip() == "accepted"
    with pytest.raises(RuntimeError, match="process failed"):
        run_bounded([sys.executable, "-c", "raise SystemExit(7)"], **kwargs)
    report = json.loads(output.with_suffix(".process.json").read_text())
    assert report["returncode"] == 7


def test_scale_child_timeout_stops_and_records_exit(tmp_path):
    output = tmp_path / "timeout"
    with pytest.raises(RuntimeError, match="process failed"):
        run_bounded([sys.executable, "-c", "import time; time.sleep(60)"],
                    directory=tmp_path, environment=dict(os.environ), output=output,
                    timeout=.05, memory_bytes=1024**3)
    report = json.loads(output.with_suffix(".process.json").read_text())
    assert report["stop"] == "timeout" and report["returncode"] != 0
    assert report["elapsed_seconds"] < 15.
