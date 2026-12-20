# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare installed fields by physical identity, never by file order."""

from collections import defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import h5py
import numpy as np


def frames(directory):
    grids = ElementTree.parse(directory / "results.xdmf").findall(".//Grid[@GridType='Uniform']")
    with h5py.File(directory / "results.h5") as stream:
        def values(node):
            name, key = node.findtext("DataItem").strip().split(":", 1)
            assert name == "results.h5"
            return stream[key][:]

        for i, grid in enumerate(grids):
            xyz = values(grid.find("Geometry"))
            cells = values(grid.find("Topology"))
            if i == 0:
                # Integer identities from the reference mesh, including connectivity.
                keys = list(map(tuple, xyz.round(11)))
                assert len(keys) == len(set(keys))
                nodes = np.array(sorted(range(len(keys)), key=keys.__getitem__))
                canonical = np.sort(np.argsort(nodes)[cells], axis=1)
                assert len(np.unique(canonical, axis=0)) == len(cells)
                elements = np.lexsort(canonical.T[::-1])
                initial = cells
            np.testing.assert_array_equal(cells, initial)
            data = {"connectivity": canonical[elements], "geometry": xyz[nodes]}
            for attr in grid.findall("Attribute"):
                order = {"Node": nodes, "Cell": elements}[attr.get("Center")]
                data[attr.get("Name")] = values(attr)[order]
            yield float(grid.find("Time").get("Value")), data


def cylinder(first, second, check):
    def read(folder):
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        assert result["metadata"]["benchmark"]["acceptable"]
        values = {series["name"]: series for series in result["history_records"]}
        with h5py.File(folder / "results.integration-points.h5") as f:
            group = f["rules/rule-000"]
            points = group["coordinates"][:].reshape(-1, 2)
            keys = points.round(11)
            assert len(np.unique(keys, axis=0)) == len(points) == 8*49
            order = np.lexsort(keys.T[::-1])
            arrays = {k: group["fields"][k][:].reshape(len(points), -1)[order]
                      for k in ("S", "CE", "CEEQ", "MISES")}
            arrays["sites"] = points[order]
        return values, arrays

    (a, x), (b, y) = read(first), read(second)
    for name in ("elastic_strain_energy", "internal_energy", "external_work",
                 "creep_dissipation", "creep_dissipation_increment"):
        for key in ("abscissa", "values"):
            check(f"{name}_{key}", a[name][key], b[name][key])
        assert a[name]["abscissa"][-1] == b[name]["abscissa"][-1] == 1000.
    for key in x:
        check("raw_"+key, x[key], y[key])
    (t, field), = frames(first)
    (s, other), = frames(second)
    assert t == s == 1000.
    check("U", field["U"], other["U"])
    check("mesh", field["geometry"], other["geometry"])
    np.testing.assert_array_equal(field["connectivity"], other["connectivity"])
    return len(a["internal_energy"]["values"])


def forming_observables(record, cup):
    """Require the published gauges as well as the underlying FE fields."""
    if cup:
        expected = dict.fromkeys(("stroke", "Dx", "Dy", "Dd"), "mm")
    else:
        expected = {"punch_stroke": "mm", **{f"{name}_work": "N mm"
                    for name in ("punch", "holder", "die")}}
        expected.update({f"edge_{y}_{gauge}_angle": "deg"
                         for y in (0, 5) for gauge in ("flange", "wall")})
    values = {}
    for item in record["quantity_records"]:
        name = item["name"]
        if name in expected:
            assert item["unit"] == expected[name] and name not in values
            values[name] = item["value"]
    assert values.keys() == expected.keys()
    if cup:
        assert values["stroke"] == 40.
    else:
        meta = record["metadata"]
        assert meta["stage"] == "released" and values["punch_stroke"] == 70.
        tools = meta["forming_tool_resultants"]
        assert abs(tools["holder"]["force"][2] + 175.) <= 1.e-5
        for name in ("punch", "holder", "die"):
            for key in ("about", "force", "moment"):
                values[name+"_"+key] = tools[name][key]
    return values


def check_tool(tool, a, b, check):
    """Compare the contact footprint as well as the integrated response."""
    assert a["resultant"]["source"] == b["resultant"]["source"] == "shell_active_reference_area"
    assert a["sliding_points"] == b["sliding_points"], (tool, a["sliding_points"], b["sliding_points"])
    for key in ("force", "moment", "about", "measure"):
        check(tool+"_"+key, a["resultant"][key], b["resultant"][key])
    for key in ("work", "translation", "max_pressure", "max_penetration",
                "friction_dissipation", "separation_release"):
        check(tool+"_"+key, a[key], b[key])


def compare(first, second):
    errors = defaultdict(float)

    def check(key, x, y):
        x, y = np.asarray(x), np.asarray(y)
        assert x.size and x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        error = float(np.max(np.abs(x-y)))
        assert error <= 1.e-10 + 1.e-8 * np.max(np.abs(x)), (key, error)
        errors[key] = max(errors[key], error)

    def history(directory, stage):
        return [json.loads(line) for line in
                (directory / stage / "history.jsonl").read_text(encoding="utf-8").splitlines()]

    if (first / "results.integration-points.h5").is_file():
        count = cylinder(first, second, check)
        return {"stations": count, "maximum_absolute_errors": errors}

    cup = (first / "draw40").is_dir()
    a, b = (forming_observables(json.loads((path / "result.json").read_text(encoding="utf-8")), cup)
            for path in (first, second))
    for key in a:
        check(key, a[key], b[key])
    if cup:
        schedule = []
        for stage, end in (("seat", 1.), ("draw15", 16.), ("draw40", 41.)):
            reference, candidate = history(first, stage), history(second, stage)
            assert reference and abs(reference[-1]["time"] - end) < 1.e-12
            for x, y in zip(reference, candidate, strict=True):
                schedule.append(x["time"])
                assert x["increment"] == y["increment"] and abs(x["time"]-y["time"]) < 1.e-12
                for tool in ("holder", "punch", "die"):
                    a, b = x["tools"][tool], y["tools"][tool]
                    if x.get("initial"):
                        assert y.get("initial") and x["time"] == 0.
                        check(tool+"_translation", a["translation"], b["translation"])
                        continue
                    check_tool(tool, a, b, check)
    else:
        def profile(folder):
            return np.loadtxt(folder / "forming/released-profile.csv", delimiter=",", skiprows=1)
        x, y = profile(first), profile(second)
        assert x.shape == (702, 4)
        check("profile", x, y)

    required = {"U", "UR_CELL", *(f"equivalent_plastic_strain_SP{i}" for i in range(1, 6))}
    count = 0
    left, right = list(frames(first)), list(frames(second))
    if not cup:
        # All 71 forming outputs and fully released state are mandatory.
        # Compare further adaptive unloading stations only where both exist.
        expected = [17.+8.*j for j in range(71)]
        for path in (left, right):
            np.testing.assert_array_equal([t for t, _ in path[:71]], expected)
            assert path[-1][0] == 578. and np.all(np.diff([t for t, _ in path]) > 0)
        pairs = ((a, b) for a in left for b in right if abs(a[0] - b[0]) < 1.e-12)
    else:
        assert schedule[0] == 0. and np.all(np.diff(schedule) > 0)
        np.testing.assert_allclose([t for t, _ in left], schedule, atol=1.e-12, rtol=0.)
        pairs = zip(left, right, strict=True)
    for (t, a), (s, b) in pairs:
        assert abs(t-s) < 1.e-12 and required <= a.keys() == b.keys()
        for key in a:
            check(key, a[key], b[key])
        count += 1
    assert count > 1
    return {"frames": count, "totals": [len(left), len(right)], "maximum_absolute_errors": errors}


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("Expected two complete result directories; enable assertions.")
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
