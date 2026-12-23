# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed public commands on a configured, disposable target."""
import argparse
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sysconfig
from uuid import uuid4

fixture = runpy.run_path(str(Path(__file__).with_name("check_ssh_recovery.py")))
require = fixture["require"]


def exercise(target, work):
    work.mkdir(parents=True)
    cli = fixture["cli"]
    cli(work, "init", "heat", "--template", "steady-heat")
    project = work / "heat"
    (project / "case.py").rename(project / "model.py")
    (project / "case.py").write_text(fixture["driver"], encoding="utf-8")
    table = project / fixture["assets"][1]
    table.parent.mkdir()
    table.write_bytes(b"45")
    inputs = [item for name in fixture["assets"] for item in ("--asset", name)]
    request = "heat-" + uuid4().hex[:12]
    arguments = [*inputs, "--", *fixture["jobs"]["drop"]]

    entry = Path(sysconfig.get_path("scripts")) / ("agentfem.exe" if os.name == "nt" else "agentfem")
    client = dict(cwd=project, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))

    def invoke(action, *args, success=True):
        command = [entry, "remote", action, target, "--json", *args]
        job = subprocess.run(command, **client, capture_output=True, timeout=180)
        require((job.returncode == 0) == success, job.stdout[-500:] + job.stderr[-500:])
        reply = json.loads(job.stdout)
        require(reply["schema"] == "agentfem.remote" and reply["action"] == action, str(reply))
        return reply

    check = invoke("check", *inputs, "--require-runtime", "petsc")
    require(check["preflight"] == "passed" and check["input_files"] == 4, str(check))
    require(invoke("status", request, success=False)["status"] == "not_found", "Request exists")
    first = invoke("run", request, "--detach", *arguments)
    require(first["status"] == "running", str(first))
    wait = invoke("fetch", request, "--wait", "0.01", success=False)
    require(wait["status"] == "unconfirmed" and wait["next"][-1] == request, str(wait))
    interrupted = False
    if os.name == "posix":
        # Ctrl-C in just this freshly created client terminal, not the remote worker.
        with subprocess.Popen([entry, "remote", "fetch", target, request, "--json"],
                              **client, stdout=subprocess.PIPE, start_new_session=True) as waiting:
            try:
                waiting.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                os.killpg(waiting.pid, signal.SIGINT)
                output, _ = waiting.communicate(timeout=10)
                interrupted = waiting.returncode != 0 and json.loads(output)["status"] == "unconfirmed"
            require(interrupted, "Local interrupt was mistaken for completion")
    require(invoke("status", request)["run_id"] == first["run_id"], "Lost identity")
    returned = invoke("fetch", request)
    result = Path(returned["record"])
    cli(project, "verify", str(result), "--json")
    original = result.read_bytes()
    retry = invoke("run", request, *arguments)
    require(first["run_id"] == retry["run_id"] == returned["run_id"]
            and returned["resources"] == retry["resources"]
            and retry["record"] == str(result) and original == result.read_bytes(), "Duplicate solve")
    table.write_bytes(b"46")
    conflict = invoke("run", request, *arguments, success=False)
    require(conflict["error"]["code"] == "AFM-HANDOFF-CONFLICT", str(conflict))
    table.write_bytes(b"45")
    stop = request + "-stop"
    started = invoke("run", stop, "--detach", *arguments)
    cancelled = invoke("cancel", stop)
    final = invoke("status", stop)
    require(started["run_id"] == cancelled["run_id"] == final["run_id"]
            and cancelled["status"] == final["status"] == "cancelled"
            and final["exit_code"] != 0, str(final))
    require(list(project.glob("outputs/*/result.json")) == [result], "Unexpected publication")
    data = json.loads(original)
    support = fixture["support"]
    field = support["read_visualization_frame"](result.parent / data["artifacts"]["fields_xdmf"], frame=0)
    return {"request": request, "run_id": first["run_id"], "preflight": check["preflight"],
            "interrupt": interrupted,
            "wait": wait["status"], "reused": True, "changed_input": conflict["error"]["code"],
            "cancelled_exit": final["exit_code"], "published": 1, **support["thermal_check"](field)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(exercise(args.target, args.work.resolve())))
