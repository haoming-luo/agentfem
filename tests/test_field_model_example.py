"""A core-only application: no runtime plug-ins, remote models or trained weights."""

import json
import os
from pathlib import Path
import subprocess
import sys


def test_review_without_learning_runtime(tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / "field_model_review.py"
    code = """
import runpy, sys
class NoLearningRuntime:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'agentfem_learning', 'neuralop',
                                      'dolfinx', 'mpi4py', 'petsc4py'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoLearningRuntime())
runpy.run_path(sys.argv[1], run_name="__main__")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=tmp_path,
        env={**os.environ, "AGENTFEM_TELEMETRY": "off"},
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    result = json.loads(proc.stdout)
    report = result["evaluation"]
    assert report["accepted"] and report["selection"]["selected"] == "series"
    choices = result["decisions"]
    assert [row["status"] for row in choices] == ["direct", "reference", "deferred"]
    assert sum(row["reference_calls"] for row in choices) == 1
    assert choices[-1]["source"] is None
    assert not list(tmp_path.iterdir())
