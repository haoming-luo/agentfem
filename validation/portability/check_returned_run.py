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
    require(path.name == "result.json" and path.parent.parent.name == "outputs", "Select a named run.")
    project = path.parents[2]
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
        values = np.asarray(grid.point_data[field])
        require(values.ndim == 1 and np.isfinite(values).all(), "Expected a finite scalar node field")
        sample = command("inspect", target, "--field", field, "--node", "0")
        require(sample["value"] == values[0] and Path(sample["source"]) == index, "Wrong field probe")
        app = build_viewer(target, field=field, association="point")
        state = app.state
        state.ready()
        try:
            app.controller.on_server_ready()
            require(not state.error and state.legend_title == field, f"Viewer error: {state.error}")
            np.testing.assert_allclose([state.range_min, state.range_max],
                                       [values.min(), values.max()], rtol=1e-12, atol=1e-12)
        finally:
            app.controller.on_server_exited()
        require(before == snapshot(moved), "Reading modified the returned project")
        with heavy.open("ab") as stream:
            stream.write(b"corrupt")
        failed = command("verify", target, expect_failure=True)
        require(failed.get("verified") is False and failed.get("issues"), "Undetected corruption")
        require(source == snapshot(project), "Original data changed")
        return {"run": info["metadata"]["run"]["run_id"], "case_sha256": expected_case, "seal": expected_seal,
                "field": field, "nodes": len(values), "unit": sample["unit"],
                "range": [float(values.min()), float(values.max())], "references": len(refs),
                "viewer": True, "unchanged": True, "tamper_rejected": True}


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
    parser.add_argument("--field", default="Temperature")
    args = parser.parse_args()
    target = args.result.resolve(strict=True)
    if target.is_file() and args.case_sha256 and args.seal:
        report = check(target, args.case_sha256, args.seal, args.field)
    elif target.is_dir() and not (args.case_sha256 or args.seal):
        records = json.loads((target / "checks.json").read_text(encoding="utf-8"))
        case, = target.glob("new user/*/case.py")
        report = [check(case.parent / "outputs" / run / "result.json",
                        records["case_sha256"].lower(), records[seal], args.field)
                  for run, seal in (("001-first", "original_seal"), ("002-second", "second_seal"))]
        require(report[0]["run"] != report[1]["run"], "Repeated run identity")
    else:
        parser.error("Specify --case-sha256 and --seal together for one result.json.")
    print(json.dumps(report))
