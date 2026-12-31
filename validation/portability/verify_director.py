# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the same Q4 tests and cantilever on installed Unix and Windows candidates."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]


def main():
    if not sys.flags.isolated or not __debug__:
        raise SystemExit("Use python -I with assertions enabled.")
    import agentfem
    from agentfem import _hill_surface

    for module in (agentfem, _hill_surface):
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError(f"Expected installed {module.__name__} in the candidate prefix.")
    if len(sys.argv) == 2:
        # Windows keeps pytest in a disposable directory outside the prefix.
        sys.path.append(str(Path(sys.argv[1]).resolve(strict=True)))
    import pytest

    tests = ROOT / "tests"
    files = [tests / "test_director_step.py", tests / "test_reduced_director_shell.py",
             *sorted(tests.glob("test_q4_*.py"))]
    with tempfile.TemporaryDirectory() as work:
        report = Path(work) / "report.xml"
        status = pytest.main(["-q", "-rs", "-o", "pythonpath=", "-p", "no:cacheprovider",
                              f"--junitxml={report}", *map(str, files)])
        if status:
            raise SystemExit(status)
        cases = ElementTree.parse(report).findall(".//testcase")
        if not cases or any(case.find("skipped") is not None for case in cases):
            raise RuntimeError("Installed Q4 acceptance requires all selected tests without skips.")
        example = runpy.run_path(str(ROOT / "examples/director_shell_bending.py"))
        response = example["run"](Path(work) / "bending")
        print(json.dumps(dict(platform=sys.platform, version=agentfem.__version__,
                              passed=len(cases), skipped=0, **response), allow_nan=False))


if __name__ == "__main__":
    main()
