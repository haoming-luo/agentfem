# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed, JIT-free motion output control. Not a material or fracture solve."""
from itertools import permutations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import xml.etree.ElementTree as ET


ORDERS = ["".join(p) for p in permutations("UVS")] + ["V", "S", "VS", "SV", "VS@0", "SV@2"]


def measure(mode, root):
    import agentfem
    import dolfinx
    import h5py
    import numpy as np
    from agentfem import fields, mesh, results, state
    from dolfinx import fem
    from mpi4py import MPI

    assert Path(agentfem.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert dolfinx.has_petsc == (mode == "petsc") and MPI.COMM_WORLD.size == 1
    domain = mesh.rectangle((0., 0.), (.006, .015), (1, 1), cell_type="triangle", comm=MPI.COMM_SELF)
    motion = state.second_order_state(fields.displacement(domain))
    motion.v.x.array.reshape(-1, 2)[:] = [0., .5]
    stress = fem.Function(fem.functionspace(domain, ("DG", 0)), name="P22")
    sources = dict(U=motion.u, V=motion.v, S=stress)
    dt = .00105322731
    cases = {}
    for key in ORDERS:
        order, _, factor = key.partition("@")
        scale = float(factor or 1)
        selected = [sources[key] for key in order]
        units = {name: unit for key, name, unit in (
            ("U", "U", "m"), ("U", "UMAG", "m"), ("V", "Velocity", "m/s"), ("S", "P22", "MPa")
        ) if key in order}
        path = root / f"{key}.xdmf"
        motion.u.x.array[:] = 0.
        with results.UnifiedXDMFTimeSeries(path, deformation_scale=scale) as series:
            for i in range(3):
                if i:
                    motion.predict_displacement(dt)
                    motion.accept_displacement()
                # Independent manufactured cell signal, not a constitutive evaluation.
                stress.interpolate(lambda x, i=i: i + 1000*x[0])
                series.write_fields(i*dt, *selected, geometry_displacement=None if "U" in order else motion.u)
        result = results.SimulationResult("motion")
        series.attach_to(result, units=units)
        saved = {k: v.unit for k, v in result.fields.items()}
        assert saved == units
        grids = ET.parse(path).findall(".//Grid[@GridType='Uniform']")
        heights, extrema = [], {}
        with h5py.File(series.h5_path) as store:
            X = store["Mesh/ReferenceGeometry"][:]
            V = np.broadcast_to([0., .5, 0.], X.shape)
            x_cell = X[store["Mesh/Topology"][:], 0].mean(axis=1)
            assert bool(store.attrs["warp_compatible"]) == ("U" in order)
            for i, grid in zip(range(3), grids, strict=True):
                assert float(grid.find("Time").get("Value")) == i*dt
                xyz = store[grid.findtext("Geometry/DataItem").split(":")[1]][:]
                np.testing.assert_allclose(xyz, X + scale*i*dt*V, rtol=0., atol=1.e-14)
                heights.append(round(float(xyz[:, 1].max()), 14))
                expected = dict(U=i*dt*V, UMAG=.5*i*dt, Velocity=V, P22=i+1000*x_cell)
                attrs = {a.get("Name"): a for a in grid.findall("Attribute")}
                assert attrs.keys() == units.keys()
                for name, attr in attrs.items():
                    assert attr.get("Center") == ("Cell" if name == "P22" else "Node")
                    values = store[attr.findtext("DataItem").split(":")[1]][:]
                    np.testing.assert_allclose(values, expected[name], rtol=0., atol=1.e-12)
                    extrema[name] = [round(float(x), 12) for x in (values.min(), values.max())]
        assert heights[-1] == {0.: .015, 1.: .01605322731, 2.: .01710645462}[scale]
        cases[key] = dict(top_m=heights, units=saved, final_min_max=extrema)
    with results.UnifiedXDMFTimeSeries(root/"control.xdmf", deformation_scale=1.) as writer:
        for rate in (motion.v, -motion.v, 2 * motion.v, motion.a / 2):
            with np.testing.assert_raises_regex(ValueError, "non-displacement"):
                writer.write_fields(0., rate)
        with np.testing.assert_raises_regex(ValueError, "requires a displacement"):
            writer.write_fields(0., stress, geometry_displacement=motion.v)
        writer.write_fields(0., motion.u)
    # Two triangles share an edge, but the primary displacement is broken.
    # Recover both traces directly from the stored topology, not by position.
    space = fem.functionspace(domain, ("DG", 1, (2,)))
    joint = state.second_order_state(space)
    joint.u.x.array.reshape(-1, 2)[space.dofmap.cell_dofs(1), 0] = .001
    joint.v.x.array[:] = .5
    with results.UnifiedXDMFTimeSeries(root/"joint.xdmf", deformation_scale=1.) as writer:
        writer.write_fields(0., joint.v, geometry_displacement=joint.u)
    with h5py.File(writer.h5_path) as store:
        nodes = store["Mesh/Topology"][:]
        expected = store["Mesh/ReferenceGeometry"][:]
        assert len(expected) == 6 and not set(nodes[0]).intersection(nodes[1])
        expected[nodes[1], 0] += .001
        frame = store["Frames/0000"]
        np.testing.assert_array_equal(frame["Geometry"][:], expected)
        np.testing.assert_array_equal(frame["Point/Velocity"][:, :2], .5)
    return dict(version=agentfem.__version__, cases=cases, joint_nodes=len(expected),
                rejected=["velocity_only", "velocity_as_U", "negated_velocity",
                          "scaled_velocity", "scaled_acceleration"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        rows = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[2:]]
        if len(rows) < 2 or set(rows[0]["cases"]) != set(ORDERS) or any(r != rows[0] for r in rows):
            raise AssertionError("Incomplete or different installed motion reports.")
        print(f"{len(rows)} motion reports agree.")
    else:
        route, output = sys.argv[1:]
        if route not in ("petsc", "windows", "emulate"):
            raise ValueError("Choose petsc, windows or emulate.")
        if route != "petsc":
            from verify_installed import guard
            guard(route)
        with TemporaryDirectory() as tmp, patch("dolfinx.jit.ffcx_jit", side_effect=AssertionError("JIT")):
            report = measure(route, Path(tmp))
        Path(output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("Motion: 36 continuous frames, a joint with six nodes and five rejected rate inputs.")
