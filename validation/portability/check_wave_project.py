# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run the installed CLI in separate processes; reopen the exact resumed result."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from check_coupled import wave_history


def check(root, mode):
    cli = [sys.executable, "-I", "-m", "agentfem._cli_entry"]
    if mode != "petsc":
        cli = [sys.executable, "-I", str(Path(__file__).with_name("verify_installed.py")),
               "--guard", mode]

    def command(*args, expected=0):
        proc = subprocess.run([*cli, *args], cwd=root, capture_output=True, timeout=120)
        assert proc.returncode == expected, (args, proc.stdout[-2500:], proc.stderr[-1000:])
        return json.loads(proc.stdout)

    def run(name, *args, expected=0):
        return command("run", "--local-runtime", "--name", name, "--json", "--",
                       *args, expected=expected)

    case = root / "case.py"
    shutil.copyfile(Path(__file__).with_name("second_order.py"), case)
    (root / "agentfem.toml").write_text(
        '[project]\nname="wave"\nentrypoint="case.py"\n', encoding="utf-8")
    assert command("check", "--json")["status"] == "passed"
    full = run("continuous", "--continuous")
    pause = run("pause", "--pause")
    assert pause["status"] == "paused" and not pause["structured_result"]
    report = json.loads((Path(pause["output_directory"]) / "report.json").read_text(encoding="utf-8"))
    assert report["accepted_steps"] == 37
    checkpoint = report["artifacts"]["checkpoint"]
    resumed = run("resume", "--resume", checkpoint)
    # The next, failed run deliberately becomes latest. Do not read it by mistake.
    rejected = run("changed", "--resume", checkpoint, "--damping", "0.70", expected=1)
    assert "time inputs" in rejected["error"]["message"], rejected
    assert not Path(rejected["result_manifest"]).exists()
    path = Path(resumed["output_directory"])
    summary = command("show", str(path), "--summary", "--json")
    assert summary["run_id"] == resumed["run_id"] != full["run_id"]
    assert summary["trust_level"] == "verified" and summary["frame_count"] == 64, summary
    evidence = command("verify", str(path), "--evidence", "--json")
    assert evidence["file_integrity"]["verified"]
    checks = evidence["recorded_verification"]
    assert checks["acceptable"] and all(c["status"] == "passed" for c in checks["claims"])
    errors = {c["name"]: c["actual"] for c in checks["claims"] if c["kind"] == "verification"}
    assert set(errors) == {f"{stage}_{field}" for stage in ("restored", "final") for field in "uva"}
    assert all(0. <= value <= .005 for value in errors.values())
    direct = wave_history(Path(full["output_directory"]) / "wave.xdmf", cells=32)
    tail = wave_history(path / "wave.xdmf", cells=32, start=37)
    np.testing.assert_allclose(tail, direct[37:], atol=1e-12, rtol=0, equal_nan=False)
    np.save("resumed.npy", tail)
    return {"case": hashlib.sha256(case.read_text(encoding="utf-8").encode()).hexdigest(),
            "run_id": resumed["run_id"], "restored_step": 37, "frames": len(tail),
            "max_abs": float(np.max(np.abs(tail - direct[37:]))),
            "rejection": rejected["error"]["message"], "errors": errors}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ("windows" if sys.platform == "win32" else "petsc")
    with TemporaryDirectory(prefix="wave project ") as tmp:
        data = check(Path(tmp), mode)
    Path("restart.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    print("Verified wave restart:", data["run_id"], data["frames"], data["max_abs"])
