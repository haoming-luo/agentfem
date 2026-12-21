# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate same-mesh control for reviewed projects using in-memory Gmsh.

Run with the installed Python. Only use inputs from authenticated CI artifacts.
The normal project must pass independently. This secondary test intercepts the
Gmsh import boundary only. No returned Python files are executed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
from unittest.mock import patch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_mesh(directory, index, record, dimension):
    path = directory / f"{index}.msh"
    if (record["dimension"] != dimension or path.is_symlink() or digest(path) != record["sha256"]):
        raise ValueError(f"Mesh identity mismatch at import {index}")
    with path.open("rb") as stream:
        if stream.readline(32).strip() != b"$MeshFormat" or stream.readline(32).strip() != b"4.1 1 8":
            raise ValueError("Expected binary MSH 4.1")
    return path


def control(project, inventory, work, *, replay):
    audit = runpy.run_path(str(Path(__file__).with_name("audit_installed.py")))
    compare = runpy.run_path(str(Path(__file__).with_name("compare_installed.py")))["compare"]
    examples, names, ignore = audit["reviewed_projects"]()
    rows = json.loads((inventory / "projects.json").read_text(encoding="utf-8"))["projects"]
    row, = [item for item in rows if item["project"] == project]
    audit["matching_projects"](examples, names, [row])
    directory = inventory / "mesh-controls" / project
    manifest = directory / "meshes.json"
    inputs = row["input_sha256"]
    if replay:
        bundle = json.loads(manifest.read_text(encoding="utf-8"))
        if bundle["inputs"] != inputs:
            raise ValueError("Mesh control belongs to different inputs")
    else:
        directory.mkdir(parents=True, exist_ok=False)
    target = work / project
    shutil.copytree(examples / project, target, ignore=ignore)
    records = solve_with_mesh(target, directory, bundle["meshes"] if replay else None)
    # The second solve must reproduce the original, independently sealed run.
    differences = compare(work, inventory / "projects", [row])
    (work / "differences.json").write_text(json.dumps(differences, allow_nan=False), encoding="utf-8")
    if not replay:
        manifest.write_text(json.dumps({"inputs": inputs, "meshes": records}, indent=2), encoding="utf-8")


def solve_with_mesh(target, directory, expected=None):
    """Run an independently reviewed input unchanged; intercept only Gmsh import."""
    from agentfem import cli, mesh

    replay = expected is not None
    records = []
    original = mesh.import_gmsh_model

    def exchange(model, comm, *, model_rank=0, gdim=3):
        if comm.size != 1 or model_rank != 0:
            raise ValueError("Mesh control requires serial execution")
        gmsh = mesh.require_gmsh()
        index = len(records)
        if replay:
            record = expected[index]
            path = checked_mesh(directory, index, record, gdim)
            previous = model.getCurrent()
            groups = sorted(model.getPhysicalGroups())
            model.add(f"control_{index}")
            try:
                gmsh.merge(str(path))
                if sorted(model.getPhysicalGroups()) != groups:
                    raise ValueError("Different physical group identities")
                domain = original(model, comm, gdim=gdim)
            finally:
                model.remove()
                model.setCurrent(previous)
        else:
            path = directory / f"{index}.msh"
            options = {"Mesh.Binary": 1, "Mesh.MshFileVersion": 4.1}
            saved = {k: gmsh.option.getNumber(k) for k in options}
            try:
                for k, v in options.items():
                    gmsh.option.setNumber(k, v)
                gmsh.write(str(path))
            finally:
                for k, v in saved.items():
                    gmsh.option.setNumber(k, v)
            record = {"dimension": gdim, "sha256": digest(path)}
            checked_mesh(directory, index, record, gdim)
            domain = original(model, comm, gdim=gdim)
        records.append(record)
        return domain

    with patch.object(mesh, "import_gmsh_model", exchange):
        if cli.main(["run", "--project", str(target), "--local-runtime", "--json"]):
            raise ValueError("Mesh control failed")
    if not records or (replay and records != expected):
        raise ValueError("Incomplete mesh control")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("inventory", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    control(args.project, args.inventory.resolve(), args.work.resolve(), replay=args.replay)
