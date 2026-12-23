# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed-wheel gate: lose both the submit and download replies on purpose.

By default run the real POSIX worker locally, replacing only SSH and file
transport. An explicitly authorized workstation can exercise the same protocol.
Use a fresh directory on both ends; keep the files for recovery and review.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from agentfem import learning
from agentfem._handoff_files import copy_files, local
from agentfem._handoff_ssh import Target


class Loopback(Target):
    _transport = "LOCAL_TEST"

    def _command(self):
        return self._worker_command()

    def _transfer(self, direction, folder, remote, names):
        relative = Path(remote).relative_to(self.root)
        dest = local(Path(self.root), relative.as_posix())
        if direction == "put":
            copy_files(folder, dest, names)
        else:
            copy_files(dest, folder, names)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def interrupt_after(action, op):
    original = Target._call

    def call(self, command, request, **params):
        answer = original(self, command, request, **params)
        if command == op:
            raise ConnectionAbortedError(op)
        return answer

    with patch.object(Target, "_call", call):
        try:
            action()
        except ConnectionAbortedError as exc:
            if exc.args == (op,):
                return
            raise
        raise RuntimeError("Expected a simulated lost reply to " + op)


def exercise(work, target):
    # This is a standalone validation program. Import only the example contract.
    example = Path(__file__).resolve().parents[2] / "examples" / "field_review"
    project = work / "source"
    project.mkdir()
    for name in ("review.py", "case.py", "problem.py", "agentfem.toml"):
        shutil.copyfile(example / name, project / name)
    sys.path.insert(0, str(project))
    from review import screen
    from problem import exact

    book = learning.FieldReviews.create(work / "ledger.sqlite", calls=1)
    ledger_id = book.ledger_id
    inputs = {"arguments": ("--hot", "450.0"), "assets": ("problem.py",)}
    job = book.plan(screen(450.0), project, **inputs)
    plan = work / "plan.json"
    plan.write_text(json.dumps(job.summary()), encoding="utf-8")
    state = target.status(job.job_id)
    require(state["status"] == "not_found", "Select an unused worker directory")
    interrupt_after(lambda: book.submit(job, target=target, authorize=True), "commit")
    require(book.remaining == 0, "Missing reservation")
    require(book.summary()["jobs"] == {job.job_id: "reserved"}, "Premature receipt")
    book = learning.FieldReviews(
        work / "ledger.sqlite", calls=1, expected_ledger=ledger_id
    )
    job = book.restore(json.loads(plan.read_bytes()), project, **inputs)
    receipt = book.submit(job, target=target)
    require(book.summary()["jobs"] == {job.job_id: "receipt"}, "Missing receipt")
    require(receipt == book.submit(job, target=target), "Retry changed the receipt")
    state = target._job_reply("status", receipt, wait=20)
    require(state["status"] == "completed", "Check worker exit: " + str(state))
    interrupt_after(lambda: book.fetch(job, target=target), "fetch")
    require(
        not (project / "outputs" / receipt["run_id"]).exists(),
        "Interrupted result published",
    )
    folder = book.fetch(job, target=target)
    require(not (folder.parent / "latest.json").exists(), "Unexpected latest pointer")

    def check(record, _folder):
        probes = {item["name"]: item for item in record["quantity_records"]}
        return all(
            probes[f"T_{i}"]["unit"] == "K"
            and abs(probes[f"T_{i}"]["value"] - t) <= 1e-7
            for i, t in enumerate(exact(450.0))
        )

    with patch.object(Target, "_call", side_effect=AssertionError("network")):
        inspected = book.inspect(job, check=check)
        snapshot = book.summary()
        require(snapshot["jobs"] == {job.job_id: "published"}, "Missing publication")
    require(
        inspected["accepted"] and inspected["run_id"] == receipt["run_id"],
        "Unverified review",
    )
    require(book.remaining == 0, "Incorrect balance")
    return {
        "transport": target._transport,
        "lost_replies": ["commit", "fetch"],
        "ledger_id": book.ledger_id,
        "allowance": snapshot,
        "remaining": book.remaining,
        "runtime_lock": receipt["runtime_lock"],
        **inspected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--ssh", nargs=3, metavar=("HOST", "PYTHON", "ROOT"))
    parser.add_argument("--authorize-transfer", action="store_true")
    options = parser.parse_args()
    work = options.work.resolve()
    if options.ssh:
        if not options.authorize_transfer:
            parser.error("Remote transfer requires --authorize-transfer")
        target = Target(*options.ssh, threads=1)
    else:
        if os.name != "posix" or options.authorize_transfer:
            parser.error("Default loopback requires POSIX and no transfer flag")
        target = Loopback("local", sys.executable, str(work / "worker"), threads=1)
    work.mkdir()
    result = json.dumps(exercise(work, target), indent=2)
    (work / "report.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
