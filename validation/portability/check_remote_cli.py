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
import sys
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
    inputs = ["--project", str(project)]
    for name in fixture["assets"]:
        inputs.extend(["--asset", name])
    request = "heat-" + uuid4().hex[:12]
    arguments = [*inputs, "--", *fixture["jobs"]["drop"]]

    entry = Path(sysconfig.get_path("scripts")) / ("agentfem.exe" if os.name == "nt" else "agentfem")
    # Run from outside the project. Every invocation starts a new client.
    client = dict(cwd=work, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))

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
    follow = [target, request, "--project", str(project)]
    wait = invoke("fetch", *follow[1:], "--wait", "0.01", success=False)
    require(wait["status"] == "unconfirmed" and
            wait["next"] == ["agentfem", "remote", "status", *follow], str(wait))
    # Kill the actual waiting Python process on Windows, not a console-script
    # wrapper. On POSIX retain the separate Ctrl-C / JSON recovery check.
    windows = os.name == "nt"
    active = [sys.executable, "-I", "-X", "utf8", "-m", "agentfem.cli"] if windows else [entry]
    with subprocess.Popen([*active, "remote", "fetch", *follow, "--json"], **client,
                          stdout=subprocess.DEVNULL if windows else subprocess.PIPE,
                          start_new_session=not windows) as waiting:
        try:
            waiting.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            if windows:
                waiting.kill()
                require(waiting.wait(timeout=10) != 0, "Waiting client did not exit")
            else:
                os.killpg(waiting.pid, signal.SIGINT)
                output, _ = waiting.communicate(timeout=10)
                require(waiting.returncode != 0 and json.loads(output)["status"] == "unconfirmed",
                        "Local interrupt was mistaken for completion")
        else:
            raise ValueError("Missed client interruption")
    require(not list(project.glob("outputs/*/result.json")), "Premature publication")
    state = invoke("status", *wait["next"][4:])
    require(state["run_id"] == first["run_id"], "Lost identity")
    returned = invoke("fetch", *follow[1:])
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
            "interrupt": True, "client_stop": "kill" if windows else "SIGINT",
            "wait": wait["status"], "reused": True, "changed_input": conflict["error"]["code"],
            "cancelled_exit": final["exit_code"], "published": 1, **support["thermal_check"](field)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    report = json.dumps(exercise(args.target, work), allow_nan=False)
    (work / "report.json").write_text(report, encoding="utf-8")
    print(report)
