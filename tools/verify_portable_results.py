# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check installed PETSc and portable runs without executing case.py or a solver.

Usage: python tools/verify_portable_results.py PETSC_RESULTS PORTABLE_RESULTS
The inputs are directories produced by validation/portability/verify_installed.py.
Writes one JSON line per comparison and a final summary on success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from agentfem.provenance import verify_manifest
from agentfem.results import read_visualization_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation" / "portability"))
import heat_verification as heat
import history_verification as history
import nonlinear_verification as nonlinear
import solid_verification as solid
from verify_installed import measure


def check_result(project, mode):
    result, = project.glob("outputs/*/result.json")
    assert verify_manifest(result).verified, project
    path, = result.parent.glob("*.xdmf")
    if project.name.startswith("transient-"):
        frames = heat.check(project)["frames"]
    else:
        frames = 1
    if project.name in solid.PROJECTS + solid.TENSION:
        solid.check(project, mode)
    if project.name in nonlinear.PROJECTS or project.name == "reaction":
        nonlinear.check(project, mode)
    if project.name in history.PROJECTS:
        history.check(project, mode)
    for i in range(frames):
        grid = read_visualization_frame(path, frame=i)
        assert grid.n_points and grid.n_cells
        if project.name in history.PROJECTS:
            for key in ("S_CELL", "CEEQ_CELL" if project.name.startswith("creep") else "VDENER_CELL"):
                assert np.isfinite(grid.cell_data[key]).all()
            for key in ("U", "RF"):
                assert np.isfinite(grid.point_data[key]).all()
        elif project.name in nonlinear.PROJECTS:
            for key in ("S_CELL", "PE_CELL", "PEEQ_CELL", "MISES_CELL"):
                assert np.isfinite(grid.cell_data[key]).all()
            for key in ("U", "RF"):
                assert np.isfinite(grid.point_data[key]).all()
        elif path.name == "fields.xdmf":
            for key in ("S", "E", "MISES"):
                assert np.isfinite(grid.cell_data[key]).all()
            assert np.isfinite(grid.point_data["U"]).all()
        else:
            assert np.isfinite(grid.point_data["Temperature"]).all()
    return frames


def wall(project, mode, nx, conductivity):
    # Recheck flux and reaction against the closed-form wall, then pair by location.
    measure(project, nx, conductivity, mode)
    path, = project.glob("outputs/*/temperature.xdmf")
    grid = read_visualization_frame(path)
    points = [tuple(p) for p in grid.points.round(12)]
    nodes = solid.ordering(points)
    assert grid.n_cells == nx * 6 and grid.n_points == (nx + 1) * 7
    cells = sorted(tuple(sorted(points[i] for i in grid.get_cell(j).point_ids))
                   for j in range(grid.n_cells))
    assert len(set(cells)) == len(cells)
    return grid.points[nodes], cells, grid.point_data["Temperature"].ravel()[nodes]


def compare_catalogs(reference, candidate):
    """Audit the two sets of bindings and bytes, never import a foreign module."""
    def read(root):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        runtime = manifest["runtime"].copy()
        for key in ("platform", "machine"):
            runtime.pop(key)
        suffix = runtime.pop("extension")
        forms, groups = manifest["forms"], manifest["groups"]
        assert forms and groups and suffix.endswith((".so", ".pyd"))
        assert all(keys and keys == sorted(set(keys)) for keys in groups.values())
        assert set().union(*groups.values()) == forms.keys()
        sizes = {}
        for key, entry in forms.items():
            binary = (root / (entry["module"] + suffix)).resolve()
            assert binary.parent == root.resolve() and binary.is_file(), key
            raw = binary.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == entry["sha256"], key
            sizes[binary] = len(raw)
        return runtime, groups, sum(sizes.values())

    baseline, a, ref_bytes = read(reference)
    runtime, b, run_bytes = read(candidate)
    assert baseline == runtime, (baseline, runtime)
    assert a.keys() == b.keys(), a.keys() ^ b.keys()
    for group, keys in a.items():
        assert keys == b[group], (group, set(keys) ^ set(b[group]))
    return {"groups": len(a), "references": sum(map(len, a.values())),
            "unique_keys": len(set().union(*a.values())),
            "reference_bytes": ref_bytes, "candidate_bytes": run_bytes}


def compare_operators(reference, candidate):
    """Compare installed stiffness and force readings, including the enriched basis."""
    a, b = (json.loads(path.read_text(encoding="utf-8")) for path in (reference, candidate))
    assert len(a) == 30 and a.keys() == b.keys()
    assert {"tet15-stiffness", "tet15-force"} <= a.keys()
    errors = {}
    for name, value in a.items():
        assert np.isfinite(value) and np.isfinite(b[name]), name
        error = abs(value - b[name])
        assert error <= 1.e-12 + 1.e-11 * abs(value), (name, error)
        errors[name] = error
    return errors


def verify(reference, candidate, *, operators=None, catalogs=None):
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled.")
    walls = {f"热传导 wall {nx}": (nx, k) for nx, k in ((30, 45), (17, 15))}
    names = (*solid.PROJECTS, *solid.TENSION, *walls, *history.PROJECTS, *nonlinear.PROJECTS, "reaction",
             *(f"transient-{cell}-1" for cell in solid.CELLS))
    for root, mode in ((reference, "petsc"), (candidate, "portable")):
        report = json.loads((root / "measurements.json").read_text(encoding="utf-8"))
        assert len(report["cases"]) == len(names)
        retries = {row.get("project") for row in report["cases"] if row.get("retry_matches_clean") is True}
        assert retries == {*history.PROJECTS, *nonlinear.PROJECTS, "reaction"}, "Missing rollback and retry evidence"
        recorded = sorted(row["case_sha256"] for row in report["cases"])
        actual = sorted(hashlib.sha256((root / n / "case.py").read_bytes()).hexdigest() for n in names)
        assert recorded == actual, f"Case scripts differ from the measured inputs in {root}"
        if mode == "petsc":
            assert report["mode"] == "petsc" and report["packages"].get("petsc4py"), "Expected PETSc control"
        else:
            assert report["mode"] in {"windows", "emulate"}
            if report["mode"] == "windows":
                assert report["packages"]["petsc4py"] is None
            assert report["unsupported"] == report["higher"] == "AFM-FORM-UNSUPPORTED"
            assert report["unrestrained"] == "AFM-SERIAL-SINGULAR"
        assert {f.parents[2].name for f in root.glob("*/outputs/*/result.json")} == set(names)
        total = sum(check_result(root / name, mode) for name in names)
        assert total == len(names) + 5 * len(solid.CELLS)
    for name, args in walls.items():
        left, right = reference / name, candidate / name
        digest = hashlib.sha256((left / "case.py").read_bytes()).hexdigest()
        assert digest == hashlib.sha256((right / "case.py").read_bytes()).hexdigest()
        points, cells, values = wall(left, "petsc", *args)
        xyz, sites, temps = wall(right, "portable", *args)
        assert sites == cells
        heat.close(points, xyz, 1e-12)
        print(json.dumps({"project": name, "sha256": digest,
                          "max_absolute_errors": {"Temperature": heat.close(temps, values)}}))
    solid.compare(reference, candidate)
    heat.compare(reference, candidate)
    nonlinear.compare(reference, candidate)
    history.compare(reference, candidate)
    if catalogs is not None:
        print(json.dumps({"catalog": compare_catalogs(*catalogs)}))
    if operators is not None:
        print(json.dumps({"operator_max_abs": compare_operators(*operators)}))
    assert not any(m in sys.modules for m in ("dolfinx", "petsc4py", "mpi4py.MPI"))
    print(json.dumps({"verified": True, "candidate": report["mode"], "projects_per_host": len(names),
                      "frames_per_host": total, "reject_retry_per_host": len(retries),
                      "solver_imports": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--catalogs", type=Path, nargs=2, metavar=("REF_FORMS", "RUN_FORMS"),
                        help="Also check both forms-v1 directories by key and digest, without loading binaries.")
    parser.add_argument("--operators", type=Path, nargs=2, metavar=("REF_JSON", "RUN_JSON"),
                        help="Also compare both installed verify_stiffness.py reports.")
    args = parser.parse_args()
    verify(args.reference, args.candidate, operators=args.operators, catalogs=args.catalogs)
