# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Reject an unavailable, explicitly selected solver on unchanged projects.

Use an installed B runtime. A refusal is a compatibility finding, never a
numerical pass. Keep these checks separate from the project success count.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "validation" / "portability" / "verify_installed.py"


def verify(mode, name):
    source = ROOT / "examples" / name
    with TemporaryDirectory() as tmp:
        project = shutil.copytree(source, Path(tmp) / name,
                                  ignore=shutil.ignore_patterns("outputs", "__pycache__"))
        # Hide only the optional provider. Leave case.py, solver intent,
        # the installed wheel and all precompiled forms untouched.
        command = [sys.executable, "-c",
                   "import runpy,sys; sys.modules['mumps']=None; sys.argv.pop(0); "
                   "runpy.run_path(sys.argv[0],run_name='__main__')",
                   str(GUARD), "--guard", mode, "run", "--json", "--local-runtime"]
        run = subprocess.run(command, cwd=project, capture_output=True, text=True,
                             encoding="utf-8", timeout=120)
        report = json.loads(run.stdout)
        assert run.returncode != 0 and report["status"] == "failed", name
        execution, = (project / "outputs").glob("*/execution.json")
        saved = json.loads(execution.read_text(encoding="utf-8"))
        for record in (report, saved):
            assert record["status"] == "failed" and not record["structured_result"]
            error = record["error"]
            assert error["code"] == "AFM-FORM-UNSUPPORTED", error
            assert "mumps" in error["message"].lower() and "PETSc" in error["message"]
        assert not (execution.parent / "result.json").exists()
        raw = (project / "case.py").read_bytes()
        assert raw == (source / "case.py").read_bytes()
        return {"project": name, "case_sha256": sha256(raw).hexdigest(),
                "requested": "mumps", "code": error["code"], "stage": error["stage"]}


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in (["windows"], ["emulate"]):
        raise SystemExit("Usage (assertions enabled): verify_solver_requests.py windows|emulate")
    for project in ("spatial_shell_press", "numisheet93_draw_bend", "nafems_creep_cylinder"):
        print(json.dumps(verify(sys.argv[1], project)))
