# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent backward-Euler checks, including the saved histories and mesh."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from solid_verification import CELLS, ordering


def expected(xyz, dim, sealed, times):
    # Insulated: dT/dt = source / (rho c). Otherwise take the discrete
    # eigenvalue of the consistent-mass Q1 stencil, not a fitted decay rate.
    if sealed:
        field = np.full((len(times), len(xyz)), 300.) + 15 * times[:, None]
        return field, 8 * (300 + 15 * times)
    n = 6
    cosine = np.cos(np.pi / n)
    eigenvalue = dim * 6 * n**2 * (1 - cosine) / (2 + cosine)
    amplitude = 10 * (1 + .01 * 2 / 8 * eigenvalue)**(-np.arange(len(times)))
    mode = np.prod(np.sin(np.pi * xyz[:, :dim]), axis=1)
    # Integral of the tensor product of linearly interpolated sine functions.
    integral = (np.sin(np.pi * np.arange(1, n) / n).sum() / n)**dim
    return 300 + amplitude[:, None] * mode, 8 * (300 + integral * amplitude)


def read(project):
    path, = project.glob("outputs/*/temperature.xdmf")
    record = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
    field, = record["field_records"]
    assert (field["name"], field["unit"], field["location"]) == ("Temperature", "K", "nodes")
    lifecycle = record["metadata"]["step"]["operator_lifecycle"]
    assert lifecycle["matrix_assembly_count"] == 1 and lifecycle["matrix_reused"]
    assert lifecycle["solve_count"] == lifecycle["rhs_assembly_count"] == 5
    cell = project.name.split("-")[1]
    dim = 3 if cell in ("hexahedron", "tetrahedron") else 2
    sealed = cell in ("triangle", "tetrahedron")
    times = np.arange(6) * .01
    frames = ET.parse(path).findall(".//Grid[@GridType='Uniform']")
    temperatures = []
    with h5py.File(path.with_suffix(".h5"), "r") as h5:
        def values(element):
            filename, key = element.findtext("DataItem").strip().split(":", 1)
            assert filename == "temperature.h5"
            return h5[key][:]

        for time, grid in zip(times, frames, strict=True):
            assert abs(float(grid.find("Time").attrib["Value"]) - time) < 1e-14
            attr, = grid.findall("Attribute")
            assert attr.attrib["Name"] == "Temperature" and attr.attrib["Center"] == "Node"
            xyz, cells = values(grid.find("Geometry")), values(grid.find("Topology"))
            assert xyz.shape == (7**dim, 3) and np.isfinite(xyz).all()
            assert cells.shape == {"triangle": (72, 3), "tetrahedron": (1296, 4),
                                   "quadrilateral": (36, 4), "hexahedron": (216, 8)}[cell]
            assert cells.dtype.kind in "iu" and cells.min() >= 0 and cells.max() < len(xyz)
            points = [tuple(p) for p in xyz.round(12)]
            nodes = ordering(points)
            topology = sorted(tuple(sorted(points[i] for i in row)) for row in cells)
            if not temperatures:
                coords, sites = xyz[nodes], topology
                assert len(set(sites)) == len(sites)
            assert np.array_equal(xyz[nodes], coords) and topology == sites
            vals = values(attr)
            assert vals.dtype == np.float64 and vals.shape == (len(xyz),)
            temperatures.append(vals[nodes])

    target, content = expected(coords, dim, sealed, times)
    histories = {r["name"]: r for r in record["history_records"]}
    center, = np.flatnonzero(np.all(np.isclose(coords[:, :dim], .5), axis=1))
    checks = {"center_temperature": target[:, center], "thermal_content": content,
              "applied_heat_rate": np.full(6, 120. if sealed else 0.),
              "outward_heat_rate": np.zeros(6),
              "heat_balance_residual": np.zeros(6) if sealed else np.r_[0., np.diff(content)]}
    data = {"Temperature": np.asarray(temperatures)}
    for name, values in checks.items():
        row = histories[name]
        assert row["abscissa_unit"] == "s"
        close(np.asarray(row["abscissa"]), times, 1e-14)
        data[name] = np.asarray(row["values"])
        close(data[name], values)
    error = close(data["Temperature"], target)
    return coords, sites, data, error


def close(actual, target, atol=1e-8):
    assert actual.shape == target.shape
    delta = float(np.max(np.abs(actual - target)))
    assert delta <= atol, delta
    return delta


def check(project):
    _, _, data, error = read(project)
    return {"name": project.name, "max_error_K": error, "frames": len(data["Temperature"]),
            "center_K": data["center_temperature"].tolist()}


def compare(reference, candidate):
    for cell in CELLS:
        name = f"transient-{cell}-1"
        a, b = reference / name, candidate / name
        digest = hashlib.sha256((a / "case.py").read_bytes()).hexdigest()
        assert digest == hashlib.sha256((b / "case.py").read_bytes()).hexdigest()
        xyz, sites, ref, _ = read(a)
        coords, cells, new, _ = read(b)
        close(coords, xyz, 1e-12)
        assert sites == cells
        print(json.dumps({"project": name, "sha256": digest, "max_absolute_errors": {
            k: close(new[k], ref[k]) for k in ref}}))


if __name__ == "__main__":
    import sys
    compare(*map(Path, sys.argv[1:]))
