# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed mechanics checks. Compare physical locations, never PETSc numbering."""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np


FLOORS = {"U": 1e-12, "UMAG": 1e-12, "E": 1e-12, "S": 1e-3, "MISES": 1e-3,
          "force": 1e-5, "moment": 1e-5, "energy": 1e-8}
PROJECTS = ("beam", "double", "strip", "combined")
CELLS = ("hexahedron", "tetrahedron", "quadrilateral", "triangle")
TENSION = tuple(f"tension-{cell}-{d}" for cell in CELLS for d in (1, 2))


def specimen(source, name):
    if name == "beam":
        return source
    if name == "double":
        return source.replace("-1.0e6", "-2.0e6")
    if name == "combined":
        return source.replace("    model.check()", """    model.body_force((1.e5, 0.))
    top = mesh.boundary(domain, lambda x: np.isclose(x[1], 0.2), name="top", tag=87)
    model.traction((0., -1.e4), on=top, name="wind")
    model.check()""")
    assert name == "strip"
    # Uniform tension with a moving support. No cantilever or steel assumptions.
    return (source.replace("plane_strain", "plane_stress").replace("210.0e9", "80.0e9")
            .replace("0.30", "0.25").replace("quadrilateral", "triangle")
            .replace("(20, 4)", "(11, 3)").replace("tag=2", "tag=37")
            .replace("(0.0, -1.0e6)", "(1.6e6, 0.0)")
            .replace("model.clamp(displacement, on=left)",
                     "model.prescribe(displacement, 1.e-4, on=left, component=0)\n"
                     "    model.fix(displacement, on=lambda x: np.isclose(x[1], 0.), component=1)"))


def difference(name, actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), name
    delta = np.max(np.abs(a - b), axis=0) if a.ndim else abs(a - b)
    scale = np.max(np.abs(b), axis=0) if b.ndim else abs(b)
    assert np.all(delta <= FLOORS[name] + 1e-8 * scale), (name, delta, scale)
    return float(np.max(delta))


def ordering(keys):
    assert len(set(keys)) == len(keys), "duplicate sampling sites"
    return sorted(range(len(keys)), key=keys.__getitem__)


def read(project):
    path, = project.glob("outputs/*/fields.xdmf")
    grid, = ET.parse(path).findall(".//Grid[@GridType='Uniform']")
    assert float(grid.find("Time").attrib["Value"]) == 0
    data = {}
    with h5py.File(path.with_suffix(".h5"), "r") as h5:
        def values(element):
            filename, key = element.findtext("DataItem").strip().split(":", 1)
            assert filename == "fields.h5"
            return h5[key][:]

        xyz, cells = values(grid.find("Geometry")), values(grid.find("Topology"))
        dim = 2
        npoints, shape = (48, (66, 3)) if project.name == "strip" else (105, (80, 4))
        if project.name in TENSION:
            _, cell, degree = project.name.split("-")
            d = int(degree)
            dim = 3 if cell in ("hexahedron", "tetrahedron") else 2
            npoints = (4*d + 1) * (2*d + 1)**(dim - 1)
            count = 4 * 2**(dim - 1)
            shape = {"triangle": (2*count, 3 if d == 1 else 6),
                     "tetrahedron": (6*count, 4 if d == 1 else 10)}.get(
                         cell, (count, (d + 1)**dim))
        assert xyz.shape == (npoints, 3) and np.isfinite(xyz).all()
        assert cells.shape == shape
        assert cells.dtype.kind in "iu" and cells.min() >= 0 and cells.max() < len(xyz)
        points = [tuple(p) for p in xyz.round(12)]
        nodes = ordering(points)
        sites = [tuple(sorted(points[i] for i in row)) for row in cells]
        elements = ordering(sites)
        tensor = (2, 2) if dim == 2 else (9,)
        shapes = {"U": (3,), "UMAG": (), "S": tensor, "E": tensor, "MISES": ()}
        for attr in grid.findall("Attribute"):
            key = attr.attrib["Name"]
            nodal = key in ("U", "UMAG")
            assert key not in data and attr.attrib["Center"] == ("Node" if nodal else "Cell")
            indices = nodes if nodal else elements
            field = values(attr)
            assert field.dtype == np.float64 and field.shape == (len(indices), *shapes[key])
            assert np.isfinite(field).all()
            data[key] = field[indices]
            if key in ("S", "E"):
                data[key] = data[key].reshape(-1, dim, dim)
        assert data.keys() == shapes.keys()
    record = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
    meta = record["metadata"]
    balance, work = meta["static_equilibrium"], meta["static_work"]
    data["force"] = np.array(balance["reaction_force_resultant"])[None, :]
    data["moment"] = balance["moment_about_origin"]["reaction"]
    data["energy"] = np.array([[work[k] for k in (
        "strain_energy", "natural_load_work", "prescribed_motion_work", "external_work")]])
    return data, xyz[nodes], sorted(sites), record


def check(project, mode):
    data, xyz, sites, record = read(project)
    meta = record["metadata"]
    balance, work = meta["static_equilibrium"], meta["static_work"]
    solve = meta["step"]["problem"]["last_solve"]
    assert solve["converged"]
    if mode != "petsc":
        assert solve["kind"] == "scipy_sparse_direct" and solve["relative_residual"] <= 1e-9
    assert {x["name"]: x["unit"] for x in record["field_records"]} == {
        "Displacement": "m", "E": "1", "S": "kg/(m*s^2)", "MISES": "kg/(m*s^2)"}
    for x in record["field_records"][1:]:
        assert x["location"] == "cells" and not x["processing"]["interelement_smoothing"]
    difference("UMAG", data["UMAG"], np.linalg.norm(data["U"], axis=1))
    multiplier = 2 if project.name == "double" else 1
    force, moment = [0., 2e5 * multiplier], 2e5 * multiplier
    if project.name == "combined":
        # Right edge + top edge + distributed horizontal force at y = 0.1 m.
        force, moment = [-2e4, 2.1e5], 2e5 + 1e4 * .5 + 2e4 * .1
    if project.name == "strip" or project.name in TENSION:
        dim = data["S"].shape[-1]
        force, moment = ([-3.2e5, 0.], 3.2e4) if dim == 2 else ([-3.2e4, 0., 0.], [0., -1600., 3200.])
        shift = 1e-4 if project.name == "strip" else 0.
        strain = np.array([2e-5, -5e-6, -5e-6])
        exact = xyz * strain
        exact[:, 0] += shift
        difference("U", data["U"], exact)
        for key, value in (("S", np.diag([1.6e6] + [0.] * (dim-1))), ("E", np.diag(strain[:dim])),
                           ("MISES", 1.6e6)):
            difference(key, data[key], np.broadcast_to(value, data[key].shape))
        energy, motion = -force[0] * 1e-5, force[0] * shift / 2
        difference("energy", data["energy"], [[energy, energy - motion, motion, energy]])
    difference("force", data["force"], [force])
    difference("moment", data["moment"], moment)
    assert balance["absolute_error"] <= 1e-8 * np.linalg.norm(force)
    assert balance["moment_about_origin"]["absolute_error"] <= 1e-8 * np.linalg.norm(moment)
    assert work["strain_energy"] > 0
    assert abs(work["energy_balance_error"]) <= 1e-8 * work["strain_energy"]
    if multiplier == 2:
        base, coords, cells, _ = read(project.parent / "beam")
        assert np.array_equal(coords, xyz) and cells == sites
        for key in data:
            difference(key, data[key], base[key] * (4 if key == "energy" else 2))
    return {"name": project.name, "max_displacement_m": float(data["UMAG"].max()),
            "force_N": data["force"][0].tolist(), "moment_Nm": data["moment"],
            "strain_energy_J": work["strain_energy"], "solve": solve}


def compare(reference, candidate):
    for name in PROJECTS + TENSION:
        a, b = reference / name, candidate / name
        digest = hashlib.sha256((a / "case.py").read_bytes()).hexdigest()
        assert digest == hashlib.sha256((b / "case.py").read_bytes()).hexdigest()
        ref, xyz, sites, left = read(a)
        new, coords, cells, right = read(b)
        assert np.max(np.abs(xyz - coords)) <= 1e-12 and sites == cells
        assert left["field_records"] == right["field_records"]
        print(json.dumps({"project": name, "sha256": digest, "max_absolute_errors": {
            k: difference(k, new[k], ref[k]) for k in ref}}))


if __name__ == "__main__":
    import sys
    compare(*map(Path, sys.argv[1:]))
