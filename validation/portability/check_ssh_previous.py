# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Create a project with a trusted earlier installation; run it unchanged and check the old record."""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import subprocess
from xml.etree import ElementTree

import numpy as np

from agentfem._handoff_ssh import Target
from agentfem.provenance import _file_digest, verify_manifest


HERE = Path(__file__).parent
comparison = runpy.run_path(str(HERE / "compare_installed.py"))
support = runpy.run_path(str(HERE / "check_project_handoff.py"))
cli, require = support["cli"], support["require"]


def historical_values(project, fields, old, new):
    """Normalize only explicit row-major Tensor layouts in old control files."""
    manifest, = project.glob("outputs/*/result.json")
    shapes = {name: tuple(shape or ()) for name, _, _, shape in fields}
    tensors = set()
    for path in manifest.parent.glob("*.xdmf"):
        grids = ElementTree.parse(path).findall(".//Grid[@GridType='Uniform']")
        for index, grid in enumerate(grids):
            for attr in grid.findall("Attribute[@AttributeType='Tensor']"):
                key = f"{path.name}/{index}/{attr.get('Center')}/{attr.get('Name')}"
                shape = shapes.get(attr.get("Name"))
                if shape not in ((2, 2), (3, 3)) or key not in old or key not in new:
                    continue
                current = np.shape(new[key])
                if (current[1:] == shape
                        and np.shape(old[key]) == (current[0], shape[0] * shape[1])):
                    old[key] = np.reshape(old[key], current, order="C")
                    tensors.add(key)
    return sorted(tensors)


def compare_versions(work, name):
    """Same-version parity is strict; report additions to the original output separately."""
    control, receiver = work / "original", work / "transfer"
    current = work / "current"
    differences = comparison["compare"](current, receiver)[name]
    units, old = comparison["inventory"](control, name)
    new_units, new = comparison["inventory"](receiver, name)
    require(units == new_units and old and old.keys() <= new.keys(), "Missing or changed original outputs")
    tensors = historical_values(control / name, units[0], old, new)
    for key in old:
        comparison["difference"](old, new, key)
    return {"keys": len(differences), "original_keys": len(old), "old_flat_tensors": tensors,
            "added": sorted(new.keys() - old.keys())}


def exercise(server, earlier, work, name):
    control, receiver = work / "original", work / "transfer"
    control.mkdir(parents=True)
    project = control / name

    def legacy(*args):
        command = [str(earlier), "-I", "-X", "utf8", "-m", "agentfem.cli", *args]
        proc = subprocess.run(command, cwd=control, capture_output=True, encoding="utf-8", timeout=90)
        require(proc.returncode == 0, proc.stdout[-500:] + proc.stderr[-500:])

    legacy("init", name, "--template", name)
    dest = receiver / name
    shutil.copytree(project, dest)
    legacy("run", "--project", name, "--json")
    old, = project.glob("outputs/*/result.json")
    original = _file_digest(old)
    cli(work, "inspect", str(old), "--json")
    cli(work, "verify", str(old), "--json")
    require(original == _file_digest(old), "Inspection changed the original manifest")
    identifiers = ("case.py", "agentfem.toml")
    hashes = {key: _file_digest(project / key) for key in identifiers}
    request = "existing-" + name
    answer = server.run(dest, request, timeout=90)
    result = Path(answer["record"])
    require(verify_manifest(result).verified, "Returned manifest failed verification")
    require(all(_file_digest(dest / key) == value for key, value in hashes.items()),
            "Case or project was modified")
    current = work / "current"
    shutil.copytree(project, current / name, ignore=shutil.ignore_patterns("outputs"))
    cli(current, "run", "--project", name, "--json")
    comparison_result = compare_versions(work, name)
    document = json.loads(old.read_text(encoding="utf-8"))
    return {"name": name, "run": answer["run_id"], "prior": document["metadata"]["run"]["run_id"],
            "previous_sha256": original, "case_sha256": hashes["case.py"],
            **comparison_result, "seal": json.loads(result.read_text())["provenance_seal"]["seal_id"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "python", "root"):
        parser.add_argument(key)
    parser.add_argument("work", type=Path)
    parser.add_argument("--earlier", type=Path, required=True, help="Trusted previous Python installation")
    parser.add_argument("--template", default="static-solid")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    machine = Target(args.host, args.python, args.root, args.config, threads=1)
    # Keep a virtual environment's interpreter path, including its symlink.
    print(json.dumps(exercise(machine, args.earlier.absolute(), args.work.resolve(), args.template)))
