# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Run an installed client with no local solver, then recheck offline in a new process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from agentfem._handoff_ssh import Target
from agentfem.provenance import _file_digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def invoke(directory, *args):
    process = subprocess.run([sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()),
                              "--cli", *args, "--json"], capture_output=True, encoding="utf-8",
                             timeout=30, cwd=directory)
    require(not process.returncode, process.stdout[-400:] + process.stderr[-400:])
    return json.loads(process.stdout)


def guard(event, args):
    if event == "import" and args[0].split(".")[0] in {
        "petsc4py", "mpi4py", "dolfinx", "pyvista", "vtk", "vtkmodules"
    }:
        raise RuntimeError(f"Unexpected client import: {args[0]}")
    if event == "exec":
        filename = Path(args[0].co_filename)
        if filename.name == "case.py" and (filename.parent / "agentfem.toml").is_file():
            raise RuntimeError("Client executed the case")


def remote(target, work):
    work.mkdir(parents=True)
    invoke(work, "init", "wall", "--template", "steady-heat")
    source = work / "wall"
    check = target.check(source, requires=["petsc"])
    require(check["preflight"] == "passed", "Target needs PETSc")
    require(target.preview(source, {"wall": []})["new_runs"] == 1, "Choose a fresh target")
    answer = target.run(source, "wall", lock=check["runtime_lock"], timeout=90)
    replay = target.run(source, "wall", max_new_runs=0)
    require(answer == replay and answer["solver"]["backend"] == "petsc", "Unexpected solve")
    result = Path(answer["record"])
    from unittest.mock import patch
    with patch.object(Target, "_transfer", side_effect=AssertionError("Unexpected SFTP")):
        remote_sample = target.inspect(target.status("wall")["receipt"], field="Temperature", node=0)["probe"]
    return {"record": result.relative_to(work).as_posix(), "run": answer["run_id"],
            "remote_sample": {k: v for k, v in remote_sample.items() if k != "source"},
            "case_sha256": _file_digest(source / "case.py"),
            "seal": invoke(work, "verify", str(result))["seal_id"]}


def offline(work, receipt):
    result = work / receipt["record"]
    require(_file_digest(work / "wall/case.py") == receipt["case_sha256"], "Case changed")
    report = invoke(work, "verify", str(result))
    require(report["verified"] and report["seal_id"] == receipt["seal"], "Incorrect result")
    info = invoke(work, "inspect", str(result))
    require(info["metadata"]["run"]["run_id"] == receipt["run"], "Wrong run")
    sample = invoke(work, "inspect", str(result), "--field", "Temperature", "--node", "0")
    if "remote_sample" in receipt:
        require({k: v for k, v in sample.items() if k != "source"} == receipt["remote_sample"],
                "Remote and returned readings differ")
    # Use the saved coordinate rather than assuming mesh enumeration.
    import h5py
    with h5py.File(result.parent / info["artifacts"]["fields_hdf5"], "r") as data:
        x = data["Frames/0000/Geometry"][0, 0]
    expected = 400. - x * 100. / (1. / 45. + 1. / 25.) / 45.
    require(sample["unit"] == "K" and sample["association"] == "point"
            and abs(sample["value"] - expected) < 1.e-8, "Incorrect wall temperature")
    return {**receipt, "node_0_K": sample["value"], "error_K": abs(sample["value"] - expected)}


if __name__ == "__main__":
    sys.addaudithook(guard)
    if sys.argv[1:2] == ["--cli"]:
        import runpy
        del sys.argv[1]
        runpy.run_module("agentfem.cli", run_name="__main__")
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--target", nargs=3, metavar=("ALIAS", "PYTHON", "ROOT"))
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    directory = args.work.resolve()
    ticket = directory / "receipt.json"
    if args.target:
        receipt = remote(Target(*args.target, config=args.config, threads=1), directory)
        with ticket.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream)
    print(json.dumps(offline(directory, json.loads(ticket.read_text(encoding="utf-8")))))
