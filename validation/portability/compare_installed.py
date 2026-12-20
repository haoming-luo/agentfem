# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare trusted installed runs by physical location, not process-local numbering."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np


def ordering(keys):
    if len(set(keys)) != len(keys):
        raise ValueError("Ambiguous mesh locations")
    return sorted(range(len(keys)), key=keys.__getitem__)


def fields(path):
    grids = ElementTree.parse(path).findall(".//Grid[@GridType='Uniform']")
    if not grids:
        raise ValueError(f"No field frames in {path.name}")
    with h5py.File(path.with_suffix(".h5"), "r") as h5:
        def read(node):
            name, key = node.findtext("DataItem").strip().split(":", 1)
            if name != path.with_suffix(".h5").name:
                raise ValueError("Expected paired local heavy data")
            return h5[key][:]

        for index, grid in enumerate(grids):
            xyz = read(grid.find("Geometry"))
            t = grid.find("Topology")
            cells = read(t)
            if cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(xyz):
                raise ValueError("Invalid connectivity")
            points = list(map(tuple, xyz.round(12)))
            sites = [tuple(sorted(points[n] for n in row)) for row in cells]
            order = {"Node": ordering(points), "Cell": ordering(sites)}
            frame = f"{path.name}/{index}"
            yield frame + "/time", float(grid.find("Time").get("Value"))
            yield frame + "/points", xyz[order["Node"]]
            yield frame + "/" + t.get("TopologyType"), np.asarray(sorted(sites))
            for field in grid.findall("Attribute"):
                center = field.get("Center")
                data = read(field)
                if len(data) != len(order[center]) or data.dtype.kind != "f" or data.itemsize != 8:
                    raise ValueError("Expected float64 field on the declared support")
                yield f"{frame}/{center}/{field.get('Name')}", data[order[center]]


def records(project):
    result, = project.glob("outputs/*/result.json")
    document = json.loads(result.read_text(encoding="utf-8"))
    if document["status"] != "completed":
        raise ValueError("Incomplete run")
    for path in sorted(result.parent.glob("*.xdmf")):
        yield from fields(path)
    if "dataset_arrays" in document["artifacts"]:
        with np.load(result.parent / "dataset/arrays.npz", allow_pickle=False) as arrays:
            for key in arrays.files:
                yield "dataset/" + key, arrays[key]
    for row in document["quantity_records"]:
        yield f"quantity/{row['name']}/{row.get('unit')}", row["value"]
    for row in document["history_records"]:
        name = row["name"]
        yield f"abscissa/{name}/{row.get('abscissa_unit')}", row["abscissa"]
        if name in {"newton_residual", "newton_iterations"}:
            # The nonlinear algorithm may take a different number of iterations.
            if not np.isfinite(row["values"]).all():
                raise ValueError("Invalid nonlinear diagnostics")
            continue
        yield f"history/{name}/{row.get('unit')}", row["values"]


def compare(reference, candidate):
    def inputs(root):
        return {path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.glob("*/case.py")}

    cases = inputs(reference)
    if not cases or cases != inputs(candidate):
        raise ValueError("Different installed projects or case.py bytes")
    differences = {}
    for name in sorted(cases):
        left, right = (dict(records(root / name)) for root in (reference, candidate))
        if not left or left.keys() != right.keys():
            raise ValueError(f"{name}: different field, quantity or history inventory")
        errors = {}
        for key in left:
            x, y = np.asarray(left[key]), np.asarray(right[key])
            if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"{name}/{key}: invalid numerical data")
            error = float(np.max(np.abs(x - y)))
            # Express the absolute tolerance for zero resultant components in
            # newtons and the work imbalance in joules, not in field units.
            atol = 1.e-11
            if key.startswith("quantity/force_balance_residual/"):
                atol = 1.e-5
            elif key.startswith("quantity/energy_balance_error/"):
                atol = 1.e-8
            if error > atol + 1.e-8 * float(np.max(np.abs(x))):
                raise ValueError(f"{name}/{key}: infinity norm difference {error}")
            errors[key] = error
        differences[name] = errors
    return differences


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
