# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise disconnect, retry, failure and budget gates on a fresh SSH target directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import runpy
import subprocess
import sys
from threading import Barrier, BrokenBarrierError
from unittest.mock import patch

from agentfem._handoff_ssh import Target
from agentfem._handoff_files import copy_files

support = runpy.run_path(str(Path(__file__).with_name("check_project_handoff.py")))
cli, require = support["cli"], support["require"]
assets = ("model.py", "数据/输入 表.csv")
jobs = {"drop": ["delay", "two words"], "second": ["normal", "two words"]}

# Force an observable running interval in the fixture only. Use the installed
# steady-heat solve, and make any duplicate execution of this workspace fail.
driver = """
from pathlib import Path
import runpy
import sys
import time

base = Path(__file__).resolve().parent
with (base / "once").open("x"):
    pass
if sys.argv[2:] != ["two words"] or (base / "数据/输入 表.csv").read_bytes() != b"45":
    raise ValueError("Input mismatch")
if sys.argv[1] == "fail":
    raise ValueError("Intentional failure")
if sys.argv[1] == "delay":
    time.sleep(6)
runpy.run_path(str(base / "model.py"), run_name="__main__")
"""


@contextmanager
def expect(code):
    try:
        yield
    except (OSError, RuntimeError, ValueError) as exc:
        require(code in str(exc), f"Expected {code}, got {exc}")
    else:
        raise ValueError(f"Missing {code}")


def cut_wait(command, **kwargs):
    """Disconnect the actual client process, never the solver."""
    require(command[0] == "ssh" and json.loads(kwargs["input"])["op"] == "fetch",
            "Unexpected transport call")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as client:
        try:
            client.communicate(kwargs["input"], timeout=1)
        except subprocess.TimeoutExpired:
            client.kill()
            client.communicate()
            raise ConnectionError("test: disconnected")
        raise ValueError("SSH wait exited before disconnection")


def retry_submission(target, project):
    """Force an SFTP PUT failure, then race two clients for the same request."""
    transfer = Target._transfer

    def partial(self, direction, folder, remote, names):
        require(direction == "put", "Expected an upload")
        # The first file is real. The second is absent in the local batch.
        transfer(self, direction, folder, remote, ["agentfem.toml", "zzz-absent.csv"])

    def submit():
        return target.submit(project, "race", assets=assets, arguments=jobs["second"])

    with patch.object(Target, "_transfer", partial), expect("AFM-SFTP"):
        submit()
    plan = target.preview(project, {"race": jobs["second"]}, assets=assets)
    require(plan["pending"] == ["race"], "Incomplete upload claimed a job")
    # Without a barrier the second submit could simply read the first
    # receipt. Exercise the atomic claim after both uploads have finished.
    ready = Barrier(2, timeout=30)

    def staged(self, direction, folder, remote, names):
        require(direction == "put", "Expected two competing uploads")
        transfer(self, direction, folder, remote, names)
        try:
            ready.wait()
        except BrokenBarrierError as exc:
            raise ConnectionError("Second upload did not reach the claim") from exc

    with patch.object(Target, "_transfer", staged), ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(submit) for _ in range(2)]
        a, b = (f.result() for f in requests)
    require(a == b, "Racing clients started distinct solvers")
    with expect("CONFLICT"):
        replace(target, threads=2).submit(project, "race", assets=assets,
                                          arguments=jobs["second"], max_new_runs=0)
    returned = target.fetch(a, project / "outputs", wait=30)
    require(returned.name == b["run_id"], "Wrong result after concurrent retry")
    return returned.name


def exercise(target, work):
    work.mkdir(parents=True)
    cli(work, "init", "heat", "--template", "steady-heat")
    project = work / "heat"
    (project / "case.py").rename(project / "model.py")
    (project / "case.py").write_text(driver, encoding="utf-8")
    (project / "数据").mkdir()
    (project / assets[1]).write_bytes(b"45")
    check = target.check(project, assets=assets, requires=["petsc", "jit"])
    require(check["preflight"] == "passed" and check["model_support"] == "unknown", str(check))
    negative = target.check(project, assets=assets, requires=["unregistered-solver"])
    require(negative["preflight"] == "blocked", "Unknown solver admitted")
    before = target.preview(project, jobs, assets=assets)
    require(before["new_runs"] == 2, "Use a fresh remote directory")
    limit = replace(target, max_upload_bytes=before["input_bytes_to_upload"] - 1)
    with expect("BUDGET"):
        limit.submit(project, "drop", assets=assets, arguments=jobs["drop"])
    with expect("BUDGET"):
        limit.run_batch(project, jobs, assets=assets, max_new_runs=2)
    with expect("BUDGET"):
        target.run_batch(project, jobs, assets=assets, max_new_runs=1)
    with expect("RUNTIME"):
        target.submit(project, "drop", assets=assets, arguments=jobs["drop"], lock="stale")
    require(target.preview(project, jobs, assets=assets)["new_runs"] == 2, "Unexpected start")
    receipt = target.submit(project, "drop", assets=assets, arguments=jobs["drop"],
                            lock=check["runtime_lock"])
    for _ in range(5):
        if target.status(receipt)["status"] == "running":
            break
    else:
        raise ValueError("No live worker detected")
    with patch.object(subprocess, "run", cut_wait), expect("test: disconnected"):
        target.fetch(receipt, project / "outputs", wait=30)
    require(target.status(receipt)["status"] == "running", "Disconnect lost the job")
    # Reconstruct only from inputs and ID in a new isolated client, without the receipt.
    result = subprocess.run([sys.executable, "-I", "-X", "utf8", __file__,
                             *sys.argv[1:], "--recover"], check=True,
                            capture_output=True, encoding="utf-8", timeout=90)
    require(json.loads(result.stdout)["run_id"] == receipt["run_id"], "Different job")
    state = target.status(receipt)
    require(state["status"] == "completed" and state["resources"]["wall_seconds"] >= 6,
            "Broken worker accounting")
    plan = target.preview(project, jobs, assets=assets)
    require(plan["verified"] == ["drop"] and plan["pending"] == ["second"], "Wrong eligibility")
    require(plan["input_bytes_to_upload"] == 0, "Duplicate input upload planned")
    require(plan["verified_local"] == ["drop"] and not plan["unreturned_bytes"],
            "Verified local copy not recognized")
    transfer = Target._transfer

    def receive_only(self, direction, *args):
        require(direction == "get", "Batch uploaded prior inputs again")
        return transfer(self, direction, *args)

    with patch.object(Target, "_transfer", side_effect=AssertionError("Budget exceeded")), expect("BUDGET"):
        replace(target, max_download_bytes=0).fetch(receipt, work / "budgeted")
    require(not (work / "budgeted" / receipt["run_id"]).exists(), "Partial return exposed")
    with patch.object(Target, "_transfer", receive_only):
        first = target.run_batch(project, jobs, assets=assets, max_new_runs=1)
    with (patch.object(Target, "_transfer", side_effect=ValueError("Unexpected payload transfer")),
          patch.object(Target, "_call", wraps=target._call) as queries):
        require(target.run_batch(project, jobs, assets=assets, max_new_runs=0) == first, "Cache miss")
        require([call.args[0] for call in queries.call_args_list] == ["batch"], "Per-job polling")
    require(first["drop"]["resources"] == state["resources"], "Missing original resource record")
    require(target.status(receipt) == state, "Repeated solve")
    bad = {"failure": ["fail", "two words"], "not-started": jobs["second"]}
    for _ in range(2):
        with expect("FAILED"):
            target.run_batch(project, bad, assets=assets, max_new_runs=2)
    last = target.preview(project, bad, assets=assets)
    require(last["failed"] == ["failure"] and last["pending"] == ["not-started"], "Wrong stop")
    failure = target.inspect(target.status("failure")["receipt"])
    require(failure["status"] == "failed" and "summary" not in failure
            and failure["failure"]["error"]["message"] == "Intentional failure",
            "Missing structured failure or confused it with a result")
    require(target.cancel(receipt) == state, "Late cancellation changed a completed result")
    stopped = target.submit(project, "stop", assets=assets, arguments=jobs["drop"])
    for _ in range(5):
        if target.status(stopped)["status"] == "running":
            break
    require(target.status(stopped)["status"] == "running", "No live worker to cancel")
    cancelled = target.cancel(stopped)
    require(cancelled["status"] == "cancelled" and abs(cancelled["exit_code"]) == 15,
            f"Unconfirmed termination: {cancelled}")
    require(target.cancel(stopped) == cancelled, "Cancellation is not idempotent")
    with expect("CANCELLED"):
        target.run(project, "stop", assets=assets, arguments=jobs["drop"], max_new_runs=0)
    limited = target.submit(project, "limit", assets=assets, arguments=jobs["drop"], timeout=2)
    with expect("TIMEOUT"):
        target.fetch(limited, project / "outputs", wait=30)
    deadline = target.status(limited)
    require(deadline["status"] == "timed_out" and deadline["exit_code"] == 124,
            "Deadline confused with client disconnect")
    require(len(list(project.glob("outputs/*/result.json"))) == 2, "Wrong published count")
    shared = retry_submission(target, project)
    # Simulate an edit after the network copy, before the result appears.
    edited = work / "edited" / "heat"
    copy_files(project, edited, ["case.py", "agentfem.toml", *assets])
    transfer = Target._transfer

    def change_during_return(self, direction, folder, remote, names):
        require(direction == "get", "Unexpected upload")
        transfer(self, direction, folder, remote, names)
        (edited / assets[1]).write_bytes(b"100")

    with patch.object(Target, "_transfer", change_during_return), expect("CHANGED"):
        target.run(edited, "race", assets=assets, arguments=jobs["second"], max_new_runs=0)
    require(not (edited / "outputs" / shared).exists(), "Stale result published")
    require(target.status("race")["receipt"]["run_id"] == shared, "Unexpected relaunch")
    measured = target.preview(project, jobs, assets=assets)["measured"]
    # A later session may have only the user's request ID and a changed project.
    (project / assets[1]).write_bytes(b"100")
    with expect("CONFLICT"):
        target.submit(project, "drop", assets=assets, arguments=jobs["drop"], max_new_runs=0)
    require(target.status("missing")["status"] == "not_found", "Unknown job guessed")
    previous = target.status("drop")
    require(previous == state, "Wrong record for original ID")
    offline = target.fetch(previous["receipt"], work / "review")
    require(offline.name == receipt["run_id"], "Returned a different run")
    cli(work, "verify", str(offline / "result.json"), "--json")
    print(json.dumps({"recovered": receipt["run_id"], "same_exit": True,
                      "concurrent_run": shared,
                      "mid_transfer_edit": "blocked",
                      "resources": measured, "original_after_edit": offline.name,
                      "failed": last["failed"], "not_started": last["pending"],
                      "diagnosis": failure["failure"]["error"],
                      "cancelled_exit": cancelled["exit_code"], "deadline": deadline["exit_code"],
                      "preflight": check["preflight"], "unknown": negative["preflight"],
                      "capacity": check["capacity"], "duplicate_payload_transfers": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias")
    parser.add_argument("python")
    parser.add_argument("target_root")
    parser.add_argument("work", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    machine = Target(args.alias, args.python, args.target_root, args.config)
    if args.recover:
        print(json.dumps(machine.run(args.work / "heat", "drop", assets=assets,
                                     arguments=jobs["drop"], max_new_runs=0, wait=60)))
    else:
        exercise(machine, args.work.resolve())
