# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check an explicit, trusted CI run with the receiving machine's installed package."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(root):
    return {path.relative_to(root): digest(path) if path.is_file() else None
            for path in root.rglob("*")}


def command(command_name, path, *options, expect_failure=False):
    run = subprocess.run([sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "--read", command_name,
                          str(path), *options, "--json"], capture_output=True, text=True,
                         encoding="utf-8", timeout=60, cwd=path.parents[3])
    require((run.returncode != 0) == expect_failure, f"{command_name}: {run.stdout[-400:]} {run.stderr[-400:]}")
    return json.loads(run.stdout)


def guard(event, args):
    if event == "import" and args[0].split(".")[0] in {"dolfinx", "petsc4py", "mpi4py"}:
        raise RuntimeError(f"Unexpected solver import: {args[0]}")
    if event == "exec":
        path = Path(args[0].co_filename)
        if path.name == "case.py" and (path.parent / "outputs").is_dir():
            raise RuntimeError("Reading a result executed its case")


def check(path, expected_case, expected_seal, field):
    import agentfem
    require(Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "Run with an installed wheel, outside the source tree.")
    require(path.name == "result.json", "Select a named run.")
    outputs = path.parents[1]
    if outputs.name != "outputs":
        # A supervised run may include the project name below outputs.
        run = json.loads(path.read_text(encoding="utf-8"))["metadata"]["run"]
        require(outputs.name == run["project"], "Unexpected run collection")
        outputs = outputs.parent
    require(outputs.name == "outputs", "Expected project outputs")
    project = outputs.parent
    require(digest(project / "case.py") == expected_case, "Input changed in transit")
    source = snapshot(project)
    with TemporaryDirectory() as temp:
        moved = Path(temp).resolve() / "复核 A" / "moved project"
        shutil.copytree(project, moved)
        # Deliberately put a different, invalid run next to the requested one.
        other = moved / "outputs" / "999-later"
        other.mkdir()
        (other / "result.json").write_text("{}", encoding="utf-8")
        target = moved / path.relative_to(project)
        before = snapshot(moved)
        verification = command("verify", target)
        require(verification["verified"] and verification["seal_id"] == expected_seal, "Seal changed")
        info = command("inspect", target)
        require(info["provenance_seal"]["seal_id"] == expected_seal and
                info["metadata"]["run"]["directory_name"] == path.parent.name, "Inspected another run")
        require(info["status"] == "completed", "Run did not complete")
        for value in info["artifacts"].values():
            require(not Path(value).is_absolute() and "\\" not in value and
                    (target.parent / value).resolve(strict=True).is_relative_to(target.parent),
                    f"Not a relative local artifact: {value}")
        index = target.parent / info["artifacts"]["fields_xdmf"]
        heavy = target.parent / info["artifacts"]["fields_hdf5"]
        refs = ET.parse(index).findall(".//DataItem[@Format='HDF']")
        require(refs, "No HDF references")
        for item in refs:
            name, _, key = item.text.strip().partition(":")
            require(key.startswith("/") and not Path(name).is_absolute() and "\\" not in name and
                    (index.parent / name).resolve(strict=True) == heavy.resolve(), "Wrong HDF companion")

        from agentfem.results import read_visualization_frame
        from agentfem.viewer import build_viewer
        import numpy as np

        grid = read_visualization_frame(index)
        fields = [(association, key, np.asarray(data[key]))
                  for association, data in (("point", grid.point_data), ("cell", grid.cell_data))
                  for key in data]
        require(all(np.isfinite(values).all() for _, _, values in fields), "Non-finite saved data")
        scalars = [(a, k, v) for a, k, v in fields if v.ndim == 1 and (field is None or field == k)]
        require(scalars, "No matching scalar field")
        probes = []
        for association, key, values in scalars:
            which = int(np.argmax(np.abs(values)))
            flag = "--node" if association == "point" else "--cell"
            sample = command("inspect", target, "--field", key, flag, str(which))
            require(sample["value"] == values[which] and Path(sample["source"]) == index
                    and sample["association"] == association, "Wrong field probe")
            probes.append({"field": key, "association": association, "unit": sample["unit"]})
        association, field, values = scalars[-1]
        app = build_viewer(target, field=field, association=association)
        state = app.state
        state.ready()
        state.cell_smoothing = False
        try:
            app.controller.on_server_ready()
            require(not state.error and state.field >= 0, f"Viewer error: {state.error}")
            selected = state.field_items[state.field + 1]
            require(selected["title"] == f"{field} · {association}", "Viewer selected a different array")
            legend = state.legend_title
            require(legend == field.replace("_", " "), f"Unexpected legend: {legend}")
            require(state.result_name == f"{target.parent.name} / {index.name}", "Viewer selected another run")
            np.testing.assert_allclose([state.range_min, state.range_max],
                                       [values.min(), values.max()], rtol=1e-12, atol=1e-12)
        finally:
            app.controller.on_server_exited()
        require(before == snapshot(moved), "Reading modified the returned project")
        with heavy.open("ab") as stream:
            stream.write(b"corrupt")
        failed = command("verify", target, expect_failure=True)
        require(failed.get("verified") is False and failed.get("issues"), "Undetected corruption")
        try:
            build_viewer(target, field=field, association=association)
        except ValueError as exc:
            require("AFM-SEAL-004" in str(exc) and heavy.name in str(exc), str(exc))
        else:
            raise ValueError("Viewer opened a changed result")
        require(source == snapshot(project), "Original data changed")
        return {"run": info["metadata"]["run"]["run_id"], "case_sha256": expected_case, "seal": expected_seal,
                "field": field, "association": association, "legend": legend,
                "nodes": grid.n_points, "cells": grid.n_cells, "probes": probes,
                "range": [float(values.min()), float(values.max())], "references": len(refs),
                "viewer": True, "unchanged": True, "tamper_rejected": True, "viewer_rejected_tamper": True}


if __name__ == "__main__":
    sys.addaudithook(guard)
    if sys.argv[1:2] == ["--read"] and sys.argv[2:3] in (["verify"], ["inspect"]):
        del sys.argv[1]
        runpy.run_module("agentfem.cli", run_name="__main__")
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Named result.json or a native acceptance artifact directory")
    parser.add_argument("--case-sha256")
    parser.add_argument("--seal")
    parser.add_argument("--field")
    args = parser.parse_args()
    target = args.result.resolve(strict=True)
    if target.is_file() and args.case_sha256 and args.seal:
        report = check(target, args.case_sha256, args.seal, args.field)
    elif target.is_dir() and not (args.case_sha256 or args.seal):
        records = json.loads((target / "checks.json").read_text(encoding="utf-8-sig"))
        root = target / "new user"
        if "projects" in records:
            projects = records["projects"]
        else:  # Initial heat-only evidence.
            case, = root.glob("*/case.py")
            projects = [{"path": case.parent.name, "case_sha256": records["case_sha256"],
                         "runs": {"001-first": records["original_seal"], "002-second": records["second_seal"]}}]
        require(projects and {p["path"] for p in projects} == {c.parent.name for c in root.glob("*/case.py")},
                "Incomplete project inventory")
        report = []
        for project in projects:
            runs = project["runs"]
            require(set(runs) == {"001-first", "002-second"}, "Missing first or repaired run")
            for name, seal in runs.items():
                path = root / project["path"] / "outputs" / name / "result.json"
                report.append(check(path, project["case_sha256"].lower(), seal, args.field))
        require(len({r["run"] for r in report}) == len(report), "Repeated run identity")
    else:
        parser.error("Specify --case-sha256 and --seal together for one result.json.")
    print(json.dumps(report))
