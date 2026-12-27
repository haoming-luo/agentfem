# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry for the editable explicit_shell_press project."""
from pathlib import Path
from runpy import run_path

_case = run_path(str(Path(__file__).with_suffix("") / "case.py"))
build = _case["build"]

if __name__ == "__main__":
    _case["main"]()
