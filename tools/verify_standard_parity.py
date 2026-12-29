# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare sealed standard results and separate five-layer probes by physical site."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from agentfem.provenance import verify_manifest
from agentfem.results import read_visualization_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from geometric_elasticity.run_elastica import reference
from portability.standard_projects import FULL, SECTIONS


def ordered(x):
    # Only the sort key is rounded. All comparisons use the original coordinate.
    key = x.round(10)
    assert len(np.unique(key, axis=0)) == len(x)
    return np.lexsort(key.T)


def verify_history(path):
    """Verify pre-integration Windows archives on POSIX, without resealing.

    A-line commit 800fd0a4 already writes portable separators. These earlier
    B-only wheels sealed Windows relative paths literally. Recreate only
    that filename layout, using byte copies of the original evidence.
    """
    if verify_manifest(path).verified:
        return
    from pathlib import PureWindowsPath
    import shutil
    import tempfile

    entries = json.loads(path.read_text(encoding="utf-8"))["artifacts"]
    assert sys.platform != "win32" and any("\\" in v for v in entries.values())
    with tempfile.TemporaryDirectory() as stage:
        staged = Path(stage) / path.name
        shutil.copyfile(path, staged)
        for name in set(entries.values()):
            parts = PureWindowsPath(name)
            assert not parts.anchor and ".." not in parts.parts and "/" not in name
            assert name == str(parts) and name != path.name
            source = path.parent.joinpath(*parts.parts)
            assert source.resolve().is_relative_to(path.parent.resolve()) and source.is_file()
            if "\\" in name:
                assert not (path.parent / name).exists()
            shutil.copyfile(source, staged.parent / name)
        assert verify_manifest(staged).verified, path


def history_data(project):
    from xml.etree import ElementTree as ET

    source = Path(__file__).resolve().parents[1] / "examples" / project.name
    for filename in ("case.py", "material.py", "agentfem.toml"):
        assert (project / filename).read_bytes() == (source / filename).read_bytes()
    results = sorted(project.glob("outputs/*/result.json"))
    assert len(results) == 6
    data = {}
    times = np.sort(np.r_[np.arange(1, 17)/8, .6, 1.4])
    for offset, state in ((0, "Q"), (3, "KAPPA")):
        segments = []
        for i, path in enumerate(results[offset:offset+3]):
            verify_history(path)
            record = json.loads(path.read_text(encoding="utf-8"))
            solve = record["metadata"]["solve"]
            assert solve["equilibrium_converged"] and solve["path_complete"] == (i != 1)
            assert record["status"] == ("partial" if i == 1 else "completed")
            xdmf = path.parent / "results.xdmf"
            frames = [float(t.get("Value")) for t in ET.parse(xdmf).findall(".//Time")]
            np.testing.assert_allclose(frames, (times, times[:9], times[8:])[i], rtol=0, atol=1e-13)
            series = {}
            for j, t in enumerate(frames):
                grid = read_visualization_frame(xdmf, frame=j)
                assert {"AGE_CELL", "P_CELL", "S_CELL", state+"_CELL"} <= set(grid.cell_data)
                assert "Displacement" in grid.point_data
                np.testing.assert_allclose(grid.cell_data["AGE_CELL"], t, rtol=0, atol=1e-12)
                for kind, fields, xyz in (("point", grid.point_data, grid.points),
                                         ("cell", grid.cell_data, grid.cell_centers().points)):
                    order = ordered(xyz)
                    if i == j == 0:
                        data[kind.title()] = xyz[order]
                    for key, field in fields.items():
                        series.setdefault(kind+"/"+key, []).append(np.asarray(field)[order])
            segments.append({k: np.stack(v) for k, v in series.items()})
        whole, pause, resume = segments
        assert whole.keys() == pause.keys() == resume.keys()
        for key, values in whole.items():
            np.testing.assert_allclose(resume[key][0], pause[key][-1], rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(np.concatenate((pause[key], resume[key][1:])), values,
                                       atol=1e-10, rtol=1e-9)
            data[state+"/"+key] = values
        with (np.load(results[offset].parent / "final.npz") as full,
              np.load(results[offset+2].parent / "final.npz") as resumed):
            assert full.files == resumed.files
            for k in full.files:
                if full[k].dtype.kind in "fiu":
                    np.testing.assert_allclose(resumed[k], full[k], rtol=1e-9, atol=1e-10)
                    data[state+"/checkpoint/"+k] = full[k]
        sample = {h["name"]: h for h in record["history_records"] if h["name"].startswith("sample.")}
        for k in ("AGE", "TEMP", "F", "E_GL", "P", "S", state):
            h = sample["sample."+k]
            np.testing.assert_allclose(h["abscissa"], times, rtol=0, atol=1e-13)
            data[state+"/sample/"+k] = np.asarray(h["values"])
        np.testing.assert_allclose(data[state+"/sample/TEMP"],
                                   np.interp(times, [0., .6, 1.4, 2.], [300., 360., 360., 300.]))
        if state == "KAPPA":
            damage = whole["cell/KAPPA_CELL"]
            assert damage.max() > 0. and (np.diff(damage, axis=0) >= -1e-13).all()
    return data


def gather(project):
    if project.name == "history_material":
        return history_data(project)
    result, = project.glob("outputs/*/result.json")
    assert verify_manifest(result).verified
    record = json.loads(result.read_text(encoding="utf-8"))
    q = {item["name"]: item["value"] for item in record["quantity_records"]}
    data = {}
    path, = result.parent.glob("*.xdmf")
    grid = read_visualization_frame(path, frame=0)
    assert grid.n_points and grid.n_cells and "U" in grid.point_data
    for center, fields, sites in (("Point", grid.point_data, grid.points),
                                  ("Cell", grid.cell_data, grid.cell_centers().points)):
        order = ordered(sites)
        data[center] = sites[order]
        for name, field in fields.items():
            data[center + "/" + name] = np.asarray(field)[order]

    name = project.name
    if name == "elliptic_plate":
        assert {"Cell/S", "Cell/E", "Cell/MISES"} <= data.keys()
        # Same five limits as nafems_le10_3d_benchmark. Compare the surface
        # recovery at D, not the closest discontinuous cell value.
        assert abs(q["surface_S22_D"] / -5.38e6 - 1.) < .05
        target = np.array([-2.76353e-5, 0., -9.8182e-5])
        assert np.linalg.norm(q["displacement_D"] - target) < .03 * np.linalg.norm(target)
        expected = -.25 * np.pi * (3.25*2.75 - 2.) * 1.e6
        assert abs(q["external_force_resultant"][2] / expected - 1.) < 5.e-5
        assert q["relative_force_balance_error"] < 1.e-9
        assert abs(q["energy_balance_error"]) < 1.e-9 * q["strain_energy"]
        for key in ("surface_S22_D", "displacement_D", "strain_energy", "reaction_force_resultant"):
            data[key] = q[key]
    elif name == "reentrant_honeycomb":
        periodic = json.loads((result.parent / "periodic_properties.json").read_text(encoding="utf-8"))
        cell = {item["name"]: item["value"] for item in periodic["quantity_records"]}
        for key in ("equilibrium_relative_errors", "periodic_relative_errors", "hill_mandel_relative_errors"):
            assert max(cell[key]) < 1.e-8
        assert cell["poisson_ratios"][0][1] < -.5 and cell["poisson_ratios"][1][0] < -.2
        assert q["relative_force_balance_error"] < 1.e-9
        assert abs(q["energy_balance_error"]) < 1.e-9 * q["strain_energy"]
        for key in ("effective_stiffness", "young_moduli", "poisson_ratios", "solid_fraction"):
            data[key] = cell[key]
        for key in ("apparent_poisson_ratio", "right_reaction", "strain_energy"):
            data[key] = q[key]
    elif name == "shell_edge_bending":
        assert q["relative_energy_error"] < 1.e-8
        assert {"Cell/SF", "Cell/SM", "Cell/SQ", "Cell/S_SP1", "Cell/S_SP2", "Cell/S_SP3",
                "Point/UR"} <= data.keys()
        data["energy"] = q["strain_energy"]
    elif name == "thermal_cylinder":
        assert {"Point/Temperature", "Cell/S", "Cell/E_TOTAL", "Cell/E_EIGEN",
                "Cell/E_MECH", "Cell/MISES", "Cell/SENER"} <= data.keys()
        audit = record["metadata"]["thermal_cylinder_reference"]
        assert audit["acceptable"] and q["relative_force_balance_error"] < 1.e-10
        assert len(audit["quantities"]) == 3 and max(audit["quantities"].values()) < .01
        data.update(audit["quantities"])
        data["energy"] = q["quadratic_system_energy"]
    else:
        curve = np.loadtxt(result.parent / "load_displacement.csv", delimiter=",", skiprows=1)
        assert np.isfinite(curve).all() and np.all(np.diff(curve[:, 0]) > 0.)
        if name == "geometric_elastic_column":
            np.testing.assert_allclose(curve[:, 0], np.linspace(0., 10700., 41), atol=1e-9, rtol=0.)
            np.testing.assert_allclose(curve[:, -1], curve[:, 0], atol=1e-6, rtol=1e-9)
            assert 11 < curve[-1, 1] < 13
            data["column_tip"] = curve[:, 1]
            data["reaction"] = curve[:, 2]
        else:
            np.testing.assert_allclose(curve[[0, -1], 0], [0., 2.], atol=2e-15, rtol=0.)
            np.testing.assert_allclose(curve[:, -1], -curve[:, 0]*1e6/(12*100**2),
                                       atol=1e-6, rtol=1e-9)
            # Adaptive stations need not coincide. Check every one against the
            # independent beam BVP; compare both FE solutions at full load.
            for load, x, y, _ in curve[1:]:
                ref = reference(load)
                np.testing.assert_allclose([x, y], [ref["x"], ref["y"]], rtol=1e-3, atol=0.)
            data["tip_and_reaction"] = curve[-1, 1:]
    return data

def section_data(root, name):
    with np.load(root / f"{name}.npz", allow_pickle=False) as fields:
        order = ordered(fields["sites"])
        assert len(fields.files) == 27
        for step in range(2):
            for k in range(5):
                assert f"{step}_layer_{k}_equivalent_plastic_strain" in fields
            assert fields[f"{step}_F"].shape == (len(order), 5, 3, 3)
        return {key: fields[key][order] for key in fields.files}


def probe_data(a, b):
    checks = [(f"{kind}_{case}", "shell_probe")
              for kind in ("triangle", "quadrilateral")
              for case in ("bend", "press", "coordinated")]
    checks.extend([("axisymmetric_creep", "direct_solver_probe"), ("periodic", "mpc_probe")])
    for name, scope in checks:
        errors = {}
        with np.load(a / f"{name}.npz") as ref, np.load(b / f"{name}.npz") as run:
            assert set(ref.files) == set(run.files) and ref.files
            for key in ref.files:
                x, y = ref[key], run[key]
                assert x.shape == y.shape and x.size and np.isfinite(x).all() and np.isfinite(y).all()
                if x.dtype.kind in "iub":
                    np.testing.assert_array_equal(x, y)
                    continue
                errors[key] = float(np.max(np.abs(x-y)))
                assert errors[key] <= 1.e-10 + 1.e-8*np.max(np.abs(x)), (name, key, errors[key])
        print(json.dumps({"project": name, "scope": scope, "max_abs": errors}), flush=True)


def field_errors(left, right, name):
    assert left.keys() == right.keys(), name
    errors = {}
    for key in left:
        x, y = np.asarray(left[key]), np.asarray(right[key])
        assert x.shape == y.shape, (name, key, x.shape, y.shape, "Check mesh identity before field comparison")
        assert x.size and np.isfinite(x).all() and np.isfinite(y).all()
        error = float(np.max(np.abs(x-y)))
        errors[key] = error
        scale = float(np.max(np.abs(x)))
        # Never divide by the response at a neutral layer or support.
        atol = 1e-12 if key in {"Point", "Cell", "sites"} else 1e-10
        assert error <= atol + 1e-8*scale, (name, key, error, scale)
    return errors


def replay_fields(name, record, control, archived, native, generated):
    """The consumer rerun must reproduce the uninstrumented installed result."""
    trace = json.loads((archived / "meshes.json").read_text(encoding="utf-8"))
    assert trace == json.loads((control / "meshes.json").read_text(encoding="utf-8"))
    assert trace["case_sha256"] == record["case_sha256"] and trace["meshes"]
    for root in (control, archived):
        assert sha256((root / name / "case.py").read_bytes()).hexdigest() == record["case_sha256"]
    for i, item in enumerate(trace["meshes"]):
        assert item["file"] == f"mesh-{i}.msh"
        assert sha256((archived / item["file"]).read_bytes()).hexdigest() == item["sha256"]
    recovered = gather(control / name)
    capture = gather(archived / name)
    return recovered, {
        "meshes": trace["meshes"],
        "independent_generation_cells": [len(generated["Cell"]), len(native["Cell"])],
        "unmodified_consumer_vs_capture": field_errors(native, capture, name),
        "replay_vs_capture": field_errors(recovered, capture, name),
    }


def compare(a, b, *, replay=None):
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled.")

    def manifest(root):
        return json.loads((root / "standard.json").read_text(encoding="utf-8"))

    checks = manifest(a)
    assert checks == manifest(b) and checks.keys() == set(FULL + SECTIONS)
    if replay:
        assert replay[0] in FULL
    for name, case in checks.items():
        assert case["scope"] == ("full" if name in FULL else "section_only")
        for root in (a, b):
            assert sha256((root / name / "case.py").read_bytes()).hexdigest() == case["case_sha256"]
        if name in FULL:
            left, right = gather(a / name), gather(b / name)
        else:
            left, right = section_data(a, name), section_data(b, name)
            updates = [json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
                       ["native_point_updates"] for root in (a, b)]
            assert updates[0] == updates[1], (name, "different material paths", updates)
            case = dict(case, native_point_updates=updates[0])
        assert left.keys() == right.keys()
        if name == "numisheet93_draw_bend":
            for root in (a, b):
                assert (root / name / "steel.csv").read_bytes() == (
                    Path(__file__).resolve().parents[1] / "examples" / name / "steel.csv").read_bytes()
        if replay and replay[0] == name:
            left, info = replay_fields(name, case, Path(replay[1]), Path(replay[2]), right, left)
            case = dict(case, mesh_replay=info)
        errors = field_errors(left, right, name)
        print(json.dumps({"project": name, **case, "max_abs": errors}), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--replay", nargs=3, metavar=("PROJECT", "PETSC_REPLAY", "MESH_ARCHIVE"),
                        help="Require recorded inputs, PETSc replay, and independent consumer agreement.")
    args = parser.parse_args()
    compare(args.reference, args.candidate, replay=args.replay)
    probe_data(args.reference, args.candidate)
