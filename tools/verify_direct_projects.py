# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Run unchanged projects from an installed runtime; audit real factor calls."""

import json
from hashlib import sha256
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation" / "portability"))
from standard_projects import run_project
from verify_installed import guard

DIRECT = ("nafems_creep_cylinder", "spatial_shell_press", "numisheet93_draw_bend")
CUP = "numisheet93_square_cup"


def worker(mode, args):
    """Observe successful factorizations, including coupled two-column solves."""
    guard(mode)
    import agentfem
    import mumps
    from agentfem.cli import main

    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    if args[0] != "run":
        return main(args)
    calls = {"mumps_factor": 0, "vector": 0, "columns": 0}
    factor, solve = mumps.Context.factor, mumps.Context.solve

    def record_factor(context, *a, **kw):
        result = factor(context, *a, **kw)
        assert context.dtype == "d" and context.factored
        calls["mumps_factor"] += 1
        return result

    def record_solve(context, rhs, *a, **kw):
        solution = solve(context, rhs, *a, **kw)
        calls["vector" if rhs.ndim == 1 else "columns"] += 1
        return solution

    mumps.Context.factor, mumps.Context.solve = record_factor, record_solve
    try:
        return main(args)
    finally:
        output = "restart-dispatch.json" if "--resume" in args else "dispatch.json"
        Path(output).write_text(json.dumps(calls), encoding="utf-8")


def accept(folder):
    run, = folder.glob("outputs/*/result.json")
    data = json.loads(run.read_text(encoding="utf-8"))
    q = {item["name"]: item["value"] for item in data["quantity_records"]}
    if folder.name == DIRECT[0]:
        assert data["metadata"]["benchmark"]["acceptable"]
    elif folder.name == DIRECT[1]:
        assert q["punch_work"] > 0. and (run.parent / "restart/peak.json").is_file()
    elif folder.name == DIRECT[2]:
        assert q["punch_stroke"] == 70. and data["metadata"]["stage"] == "released"
        assert abs(data["metadata"]["forming_tool_resultants"]["holder"]["force"][2] + 175.) <= 1.e-5
        profile = np.loadtxt(run.parent / "forming/released-profile.csv", delimiter=",", skiprows=1)
        assert profile.shape == (702, 4) and np.isfinite(profile).all()
    else:
        assert folder.name == CUP and q["stroke"] == 40.
        assert all(np.isfinite(q[k]) and q[k] > 0 for k in ("Dx", "Dy", "Dd"))

    return q


def check_restart(full, resumed):
    import h5py
    import xml.etree.ElementTree as ET

    def times(folder):
        return [float(row.get("Value")) for row in ET.parse(folder / "results.xdmf").iter("Time")]

    initial, following = times(full), times(resumed)
    assert following[0] == 569. and following[-1] == 578.
    start = initial.index(following[0])
    assert initial[start:] == following
    with h5py.File(full / "results.h5") as original, h5py.File(resumed / "results.h5") as actual:
        for j in range(len(following)):
            source, replay = original[f"Frames/{j+start:04}"], actual[f"Frames/{j:04}"]
            for group in ("Point", "Cell"):
                assert set(source[group]) == set(replay[group])
                for key in source[group]:
                    np.testing.assert_array_equal(source[group][key][:], replay[group][key][:])
            np.testing.assert_array_equal(source["Geometry"][:], replay["Geometry"][:])
        np.testing.assert_array_equal(original["Mesh/Topology"][:], actual["Mesh/Topology"][:])
    path = "forming/released-profile.csv"
    assert (full / path).read_bytes() == (resumed / path).read_bytes()
    return len(following)


def verify(mode, target, *projects):
    allowed = (*DIRECT, CUP)
    for name in projects or allowed:
        if name not in allowed:
            raise ValueError(f"Unknown verification project: {name}")
        print(name, flush=True)
        folder = shutil.copytree(ROOT / "examples" / name, target / name,
                                 ignore=shutil.ignore_patterns("outputs", "__pycache__"))
        case = folder / "case.py"
        digest = sha256(case.read_bytes()).hexdigest()
        cli = [sys.executable, str(Path(__file__).resolve()), "--worker", mode]
        run_project(cli, folder, run_timeout=3600)
        calls = json.loads((folder / "dispatch.json").read_text(encoding="utf-8"))
        if name in DIRECT:
            assert calls["mumps_factor"] > 0 and calls["vector"] > 0
            if name == DIRECT[2]:
                assert calls["columns"] >= 560
        else:
            assert not any(calls.values())
        assert sha256(case.read_bytes()).hexdigest() == digest
        report = {"case_sha256": digest, "calls": calls, "quantities": accept(folder)}
        run, = folder.glob("outputs/*/result.json")
        report["seal"] = json.loads(run.read_text(encoding="utf-8"))["provenance_seal"]["seal_id"]
        if name in (CUP, DIRECT[2]):
            if name == CUP:
                sys.path.insert(0, str(ROOT / "validation" / "spatial_shell"))
                from square_cup import audit, check_restart as compare_restart
                report["physical_checks"] = audit(run.parent)
                checkpoint = run.parent / "restart/draw15.json"
            else:
                compare_restart = check_restart
                checkpoint = run.parent / "forming/states/stroke-69"
            run_project(cli, folder, "--resume", str(checkpoint), run_timeout=3600)
            other, = (p for p in folder.glob("outputs/*/result.json") if p != run)
            report["exact_restart_frames"] = compare_restart(run.parent, other.parent)
            report["restart_seal"] = json.loads(other.read_text(encoding="utf-8"))["provenance_seal"]["seal_id"]
            restart = json.loads((folder / "restart-dispatch.json").read_text(encoding="utf-8"))
            if name == CUP:
                assert not any(restart.values())
            else:
                assert restart["mumps_factor"] > 0 and restart["columns"] > 0
            report["restart_calls"] = restart
        print(json.dumps(report), flush=True)
        (folder / "acceptance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires active assertions.")
    if sys.argv[1] == "--worker":
        sys.exit(worker(sys.argv[2], sys.argv[3:]))
    verify(sys.argv[1], Path(sys.argv[2]).resolve(), *sys.argv[3:])
