"""Discovery must work even when the numerical runtime cannot initialize."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import agentfem


def _cli_env(tmp_path):
    # Pytest's source path isn't inherited by a fresh interpreter. Follow
    # the actual package under test, including when testing an installed wheel.
    return {**os.environ, "PYTHONPATH": str(Path(agentfem.__file__).resolve().parents[1]),
            "AGENTFEM_STATE_HOME": str(tmp_path / "state"), "AGENTFEM_TELEMETRY": "off"}


@pytest.mark.parametrize("arguments,expected_code,expected_text", [
    (["--help"], 0, "usage: agentfem"),
    (["--version"], 0, agentfem.__version__),
    (["init", "--help"], 0, "--template"),
    (["run", "--help"], 0, "--name"),
    (["doctor", "--help"], 0, "--json"),
    (["unknown-command"], 2, "invalid choice"),
])
def test_cli_help_version_and_usage_do_not_import_numerical_runtime(
    tmp_path, arguments, expected_code, expected_text,
):
    code = '''
import importlib.abc
import sys
class DenyNumericalImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"mpi4py", "dolfinx", "petsc4py"}:
            raise AssertionError("Discovery imported numerical runtime: " + fullname)
sys.meta_path.insert(0, DenyNumericalImport())
from agentfem.cli import main
raise SystemExit(main())
'''
    result = subprocess.run([sys.executable, "-c", code, *arguments],
                            cwd=tmp_path, env=_cli_env(tmp_path),
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == expected_code, result.stdout + result.stderr
    assert expected_text in result.stdout + result.stderr


def test_deferred_mpi_uses_real_module_without_guessing_rank(monkeypatch):
    from types import ModuleType, SimpleNamespace
    from agentfem import cli

    package = ModuleType("mpi4py")
    communicator = object()
    runtime = SimpleNamespace(COMM_WORLD=communicator)
    package.MPI = runtime
    monkeypatch.setitem(sys.modules, "mpi4py", package)
    monkeypatch.setattr(cli, "MPI", cli._DeferredMPI())
    assert cli.MPI.COMM_WORLD is communicator
    assert cli.MPI is runtime


def test_doctor_cli_reports_missing_scipy_without_crashing(tmp_path):
    code = '''
import importlib.abc
import sys
class MissingScipy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "scipy":
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")
sys.meta_path.insert(0, MissingScipy())
from agentfem.cli import main
raise SystemExit(main(["doctor", "--json"]))
'''
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
        cwd=tmp_path, env=_cli_env(tmp_path),
    )
    assert result.returncode == 2, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["solver_ready"] is False
    assert report["required"]["scipy"]["available"] is False
    assert "No module named 'scipy'" in report["required"]["scipy"]["error"]
    assert "Traceback" not in result.stderr
