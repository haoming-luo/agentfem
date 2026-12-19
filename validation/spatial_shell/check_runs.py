# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent artifact reader. Run with one or both output directories."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree
import h5py
import numpy as np


def fields(root, *, published=True):
    result = json.loads((root / "result.json").read_text()) if published else None
    if published:
        assert result["status"] == "completed"
        assert all((root / v).is_file() for v in result["artifacts"].values())
    grids = ElementTree.parse(root / "results.xdmf").findall(".//Grid[@GridType='Uniform']")
    times = np.asarray([float(g.find("Time").get("Value")) for g in grids])
    assert np.all(np.diff(times) > 0)
    with h5py.File(root / "results.h5", "r") as f:

        def read(item):
            name, path = item.text.strip().split(":")
            assert name == "results.h5"
            array = f[path][...]
            assert tuple(map(int, item.get("Dimensions").split())) == array.shape
            assert np.isfinite(array).all()
            return array

        xyz = read(grids[0].find("Geometry/DataItem"))
        snapshots = []
        for g in grids:
            np.testing.assert_array_equal(read(g.find("Geometry/DataItem")), xyz)
            read(g.find("Topology/DataItem"))
            frames = {a.get("Name"): read(a.find("DataItem")) for a in g.findall("Attribute")}
            assert all("equivalent_plastic_strain_SP" + str(i) in frames for i in range(1, 6))
            np.testing.assert_allclose(
                np.linalg.norm(frames["U"], axis=1), frames["UMAG"].ravel(), atol=1e-11
            )
            snapshots.append(frames)
    return result, times, snapshots


def draw_bend(root):
    result, times, _ = fields(root)
    q = {a["name"]: a["value"] for a in result["quantity_records"]}
    for edge in (0, 5):
        angle = abs(q[f"edge_{edge}_flange_angle"])
        assert abs(angle - 16.585345) < 1.0e-5
    assert q["punch_stroke"] == 70 and len(times) == 141
    states = root / "forming/states"
    for i in range(1, 71):
        row = json.loads((states / f"stroke-{i}/shell.json").read_text())
        assert row["time"] == times[0] + 8 * i
    print(
        json.dumps(
            dict(
                old_profile_angle_deg=angle,
                frames=len(times),
                stations=70,
                increments=560,
                external_difference_deg=17.1 - angle,
            )
        )
    )


def inspect(root):
    result, times, snapshots = fields(root)
    data = [json.loads(x) for x in (root / "tools/history.jsonl").read_text().splitlines()]
    np.testing.assert_array_equal(times, [d["time"] for d in data])
    np.testing.assert_array_equal(np.arange(len(times)), [d["increment"] for d in data])
    np.testing.assert_allclose(snapshots[0]["U"], 0.0, atol=1.0e-13)
    assert times[0] == 0 and times[-1] == 2
    force = []
    for t, d in zip(times, data):
        for name, row in d["tools"].items():
            z = -4 * min(t, 2.0 - t) if name == "punch" else -2 * max(0.0, t - 1)
            np.testing.assert_allclose(row["translation"], [0.0, 0.0, z], atol=1.0e-12)
            if t:
                assert row["friction_dissipation"] >= 0 and row["max_penetration"] < 0.01
        force.append([r["resultant"]["force"][2] if t else 0.0 for r in d["tools"].values()])
    force = np.abs(force)
    peak = int(np.argmax(force[:, 0]))
    assert times[peak] == 1 and np.max(force[-1]) == 0
    assert np.count_nonzero(np.all(force > 0.01 * force[peak, 0], axis=1)) >= 3
    separated = peak + np.flatnonzero(np.max(force[peak:], axis=1) == 0.0)[0]
    assert peak < separated < len(times) - 1
    with np.load(root / "tools/triangles.npz") as geo:
        assert geo["tool0_triangles"].shape == (3200, 3)
        assert np.isclose(geo["tool0_vertices"][:, 2].min(), 0.55)
    with np.load(root / "peak/accepted_contact_points.npz") as a:
        with (root / "peak/accepted_contact_points.json").open() as stream:
            m = json.load(stream)
        assert m["accepted_increment"] == peak
        shear = a["surface_friction_tractions"]
        assert np.all(np.linalg.norm(shear, axis=1) <= 0.12 * a["normal_pressures"] + 1.0e-8)
        p = a["normal_pressures"][:, None] * a["surface_normals"] - shear
        for info in m["pairs"]:
            i = a["pair_index"] == info["pair_index"]
            row = data[peak]["tools"][info["constraint_name"]]["resultant"]
            w = a["reference_weights"][i]
            np.testing.assert_allclose(w @ p[i], row["force"], atol=1e-8)
            np.testing.assert_allclose(
                w @ np.cross(a["slave_positions"][i], p[i]), row["moment"], atol=1e-8
            )
    points = np.loadtxt(root / "unloaded.csv", delimiter=",", skiprows=1)
    assert points.shape == (183, 5) and np.unique(points[:, 1]).size == 3
    assert np.linalg.norm(snapshots[-1]["U"] - snapshots[peak]["U"]) > 1.0e-3
    print(
        json.dumps(
            dict(
                frames=len(times),
                peak=peak,
                separated=int(separated),
                peak_N=force[peak, 0],
                free_path_min_mm=float(points[:, 4].min()),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--spatial", type=Path)
    args = parser.parse_args()
    if not args.profile and not args.spatial:
        parser.error("Pass a profile or a spatial run directory")
    if args.profile:
        draw_bend(args.profile)
    if args.spatial:
        inspect(args.spatial)
