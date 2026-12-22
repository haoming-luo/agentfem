# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exchange trusted projects between installed builds in the same CI run."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import sys
from unittest.mock import patch

import agentfem
from agentfem import _handoff as jobs
from agentfem._handoff_files import copy_files, inputs
from agentfem._handoff_wsl import WSLTarget

here = Path(__file__).resolve().parent
support = runpy.run_path(str(here / "check_project_handoff.py"))
cli, require = support["cli"], support["require"]
compare = runpy.run_path(str(here / "compare_installed.py"))["compare"]
templates = ("steady-heat", "static-solid")
assets = ("资料/交接 说明.txt",)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(folder):
    folder.mkdir(parents=True)
    plans = {}
    for name in templates:
        cli(folder, "init", name, "--template", name)
        project = folder / name
        note = project / assets[0]
        note.parent.mkdir()
        note.write_text("跨机复核 " + name, encoding="utf-8")
        plans[name] = inputs(project, assets, check_runtime=False)
        cli(folder, "run", "--project", str(project), "--json")
        result, = project.glob("outputs/**/result.json")
        require(read(result)["status"] == "completed", "Incomplete baseline")
    write(folder / "plans.json", plans)


def stage(source, root):
    plans = read(source / "plans.json")
    require(set(plans) == set(templates), "Missing request")
    for name, plan in plans.items():
        project = source / name
        require(inputs(project, assets, check_runtime=False) == plan, "Altered project")
        copy_files(project, root / name, plan["files"])
    return plans


def solve(source, target):
    from agentfem.platforms import runtime_report
    from agentfem.provenance import runtime_manifest

    runtime_report(initialize_numerics=True)
    lock = runtime_manifest()
    root = target.parent / "输入 projects"
    plans = stage(source, root)
    for name in plans:
        receipt = jobs.submit(root / name, target, name, assets=assets, expected_runtime=lock)
        retry = jobs.submit(root / name, target, name, assets=assets, max_new_runs=0, expected_runtime=lock)
        require(receipt == retry and receipt["digest"] == plans[name]["digest"], "Duplicate submission")
    write(target / "system.json", platform.system())


def recover_directory(target, name, output, plan):
    receipt = read(target / name / "request.json")
    require(receipt["digest"] == plan["digest"] and receipt["request"] == name
            and receipt["runtime_lock"], "Wrong request or unlocked target")
    retained = []

    def interrupt(origin, staging, names):
        if not retained:
            payload, = [key for key in names if key.endswith(".h5")]
            retained.append(payload)
            copy_files(origin, staging, retained)
            raise InterruptedError("cut after HDF5")
        require(retained[0] not in names, "Repeated the HDF5 transfer")
        copy_files(origin, staging, names)

    with patch.object(jobs, "copy_files", side_effect=interrupt):
        try:
            jobs.fetch(target, receipt, output)
        except InterruptedError:
            require(retained and not (output / receipt["run_id"]).exists(), "Partial result exposed")
        else:
            raise ValueError("Missed interruption")
        saved = jobs.fetch(target, receipt, output)
    require(jobs.fetch(target, receipt, output) == saved, "Changed publication on replay")
    return saved, receipt


def recover_wsl(server, project, name, plan):
    check = server.check(project, assets=assets, requires=["petsc", "jit"])
    require(check["preflight"] == "passed" and check["system"] == "Linux", str(check))
    negative = server.check(project, assets=assets, requires=["unregistered-solver"])
    require(negative["preflight"] == "blocked", "Unknown solver admitted")
    receipt = server.submit(project, name, assets=assets, lock=check["runtime_lock"])
    # Discard client state and reconnect by ID only.
    server = replace(server, max_upload_bytes=0)
    recovered = server.status(name)["receipt"]
    require(recovered == receipt and recovered["digest"] == plan["digest"], "Wrong reconnect")
    output = project / "outputs"
    copy = shutil.copyfileobj
    offsets = []

    def cut(src, dst, *args, **kwargs):
        if Path(dst.name).suffix != ".h5":
            return copy(src, dst, *args, **kwargs)
        offsets.append(Path(src.name).stat().st_size // 2)
        dst.write(src.read(offsets[0]))
        raise InterruptedError("partial HDF5")

    with patch.object(shutil, "copyfileobj", cut):
        try:
            server.fetch(recovered, output, wait=180)
        except InterruptedError:
            require(not (output / recovered["run_id"]).exists(), "Partial result exposed")
        else:
            raise ValueError("Missed interruption")
    summary = server.preview(project, {name: []}, assets=assets)
    require(summary["new_runs"] == 0 and offsets and summary["recoverable_bytes"][name] >= offsets[0] > 0, "Missing resume")
    limited = replace(server, max_download_bytes=summary["download_bytes"][name])

    def resume(src, dst, *args, **kwargs):
        if Path(dst.name).suffix == ".h5":
            offsets.append(src.tell())
        return copy(src, dst, *args, **kwargs)

    with patch.object(shutil, "copyfileobj", resume):
        saved = limited.fetch(recovered, output)
    require(offsets == [offsets[0], offsets[0]], "Did not resume at verified byte")
    require(limited.fetch(recovered, output) == saved, "Repeated download")
    return saved, {**recovered, "resumed_hdf5_bytes": offsets[0]}


def receive(source, destination, target, system, server):
    if not server:
        require(read(target / "system.json") == system, "Unexpected target system")
    plans = stage(source, destination)
    answers = {}
    for name, plan in plans.items():
        project = destination / name
        outputs = project / "outputs"
        outputs.mkdir(exist_ok=True)
        latest = outputs / "latest.json"
        latest.write_bytes(b'{"local":true}')
        if server:
            saved, receipt = recover_wsl(server, project, name, plan)
        else:
            saved, receipt = recover_directory(target, name, outputs, plan)
        require(saved.name == receipt["run_id"] and latest.read_bytes() == b'{"local":true}'
                and not list(outputs.glob(".transfer-*")), "Incorrect publication")
        result = saved / "result.json"
        seal = read(result)["provenance_seal"]["seal_id"]
        run = subprocess.run([sys.executable, "-I", "-X", "utf8", str(here / "check_returned_run.py"),
                              str(result), "--case-sha256", plan["files"]["case.py"]["sha256"],
                              "--seal", seal], capture_output=True, encoding="utf-8", timeout=180)
        require(run.returncode == 0, run.stdout[-500:] + run.stderr[-1400:])
        answers[name] = json.loads(run.stdout)
        require(answers[name]["run"] == receipt["run_id"], "Wrong run in viewer")
        require(inputs(project, assets, check_runtime=False) == plan, "Changed local input")
        answers[name]["runtime_lock"] = receipt["runtime_lock"]
        if server:
            answers[name]["resumed_hdf5_bytes"] = receipt["resumed_hdf5_bytes"]
    differences = compare(source, destination)
    report = dict(system=system, receiver=platform.system(), returned=answers, differences=differences)
    write(destination / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "solve", "receive"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--system")
    parser.add_argument("--wsl", nargs=3, metavar=("DISTRO", "PYTHON", "ROOT"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    require(Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), "Use installed build")
    if args.action == "prepare":
        prepare(args.source.resolve())
    elif args.action == "solve":
        solve(args.source.resolve(), args.target.resolve())
    else:
        client = WSLTarget(*args.wsl, threads=1) if args.wsl else None
        receive(args.source.resolve(), args.destination.resolve(), args.target, args.system, client)
