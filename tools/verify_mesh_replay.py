# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Record or replay the actual Gmsh inputs of an unchanged, single-rank case.

Only for trusted projects in an isolated validation process. Neither path
reads a result field. The replay replaces mesh generation, not assembly.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


def run(mode, source, destination, archive=None):
    if not __debug__:
        raise RuntimeError("Enable assertions for verification.")
    if mode != "petsc":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation" / "portability"))
        from verify_installed import guard
        guard(mode)
    import agentfem
    from agentfem.cli import main
    import gmsh

    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    destination.mkdir(parents=True, exist_ok=False)
    project = destination / source.name
    shutil.copytree(source, project, ignore=shutil.ignore_patterns("outputs", "__pycache__"))
    trace = {"case_sha256": sha256((project / "case.py").read_bytes()).hexdigest(), "meshes": []}
    if archive:
        expected = json.loads((archive / "meshes.json").read_text(encoding="utf-8"))
        assert trace["case_sha256"] == expected["case_sha256"]
    generate = gmsh.model.mesh.generate

    def mesh_input(dim=3):
        serial = len(trace["meshes"])
        name = f"mesh-{serial}.msh"
        if archive:
            path = archive / name
            item = expected["meshes"][serial]
            assert dim == item["dimension"] and name == item["file"]
            assert sha256(path.read_bytes()).hexdigest() == item["sha256"]
            gmsh.clear()
            gmsh.open(str(path))
        else:
            generate(dim)
            path = destination / name
            previous = gmsh.option.getNumber("Mesh.Binary")
            try:
                gmsh.option.setNumber("Mesh.Binary", 1)
                gmsh.write(str(path))
            finally:
                gmsh.option.setNumber("Mesh.Binary", previous)
        trace["meshes"].append({"file": name, "sha256": sha256(path.read_bytes()).hexdigest(),
                                "dimension": dim, "cells": sum(map(len, gmsh.model.mesh.getElements(dim)[1]))})

    with patch.object(gmsh.model.mesh, "generate", mesh_input):
        assert main(["run", "--project", str(project), "--local-runtime", "--json"]) == 0
    assert trace["meshes"] and (not archive or trace == expected)
    assert main(["verify", "--project", str(project), "--json"]) == 0
    (destination / "meshes.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("windows", "emulate", "petsc"))
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--replay", type=Path)
    args = cli.parse_args()
    run(args.mode, args.source.resolve(), args.destination.resolve(),
        args.replay.resolve() if args.replay else None)
