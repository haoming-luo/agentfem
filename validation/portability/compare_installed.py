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


def material_points(path):
    """Match quadrature observations by physical site, independent of cell IDs."""
    with h5py.File(path) as archive:
        for rule, group in archive["rules"].items():
            coordinates = group["coordinates"][:]
            xyz = coordinates.reshape(-1, coordinates.shape[-1])
            ids = ordering(list(map(tuple, xyz.round(12))))
            yield f"points/{rule}/xyz", xyz[ids]
            for name, dataset in group["fields"].items():
                values = dataset[:]
                if values.shape[:2] != coordinates.shape[:2]:
                    raise ValueError(f"Unaligned integration point field {name}")
                yield f"points/{rule}/{name}", values.reshape((len(ids), *values.shape[2:]))[ids]


def records(result, document):
    if document["status"] != "completed":
        raise ValueError("Incomplete run")
    outputs = sorted(result.parent.glob("*.xdmf"))
    if document["field_records"] and not outputs:
        raise ValueError("Missing field output")
    for path in outputs:
        yield from fields(path)
    if "integration_points_hdf5" in document["artifacts"]:
        points, = result.parent.glob("*.integration-points.h5")
        yield from material_points(points)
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


def inventory(root, name):
    result, = (root / name).glob("outputs/*/result.json")
    document = json.loads(result.read_text(encoding="utf-8"))
    fields = sorted((row["name"], row.get("unit"), row.get("location"), row.get("value_shape"))
                    for row in document["field_records"])
    data = {}
    for key, value in records(result, document):
        if key in data:
            raise ValueError(f"{name}: duplicate result key {key}")
        data[key] = value
    return fields, data


# A residual is the small difference of much larger terms. Check the two
# balances independently against the reference scale in the same units.
_BALANCE_SCALES = {
    "quantity/force_balance_residual": ("external_force_resultant", "reaction_force_resultant"),
    "quantity/energy_balance_error": ("strain_energy", "external_work"),
}
_RELATIVE_BALANCES = {
    "history/heat_balance_relative/1", "history/free_thermal_residual_relative/1",
    "quantity/relative_force_balance_error/1",
}


def norm(values):
    return float(np.max(np.abs(values)))


def difference(left, right, key):
    x, y = np.asarray(left[key]), np.asarray(right[key])
    if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{key}: invalid numerical data")
    error = norm(x - y)
    limit = 1.e-11 + 1.e-8 * norm(x)
    group, _, entry = key.partition("/")
    name, _, unit = entry.partition("/")
    metric = f"{group}/{name}"
    if metric in _BALANCE_SCALES:
        scale = max(norm(left[f"{group}/{term}/{unit}"]) for term in _BALANCE_SCALES[metric])
        limit = 1.e-11 + 1.e-10 * scale
    elif key in _RELATIVE_BALANCES:
        limit = 1.e-8
    elif metric == "history/mechanical_energy_residual":
        # Incremental work can include startup, thermal and integration defects.
        # Compare the trajectory, allowing cancellation in the energy difference.
        scale = max(norm(left[f"history/{term}/{unit}"])
                    for term in ("internal_energy", "external_work"))
        limit += 128 * np.finfo(float).eps * scale
    if metric in _BALANCE_SCALES or key in _RELATIVE_BALANCES:
        if max(norm(x), norm(y)) > limit:
            raise ValueError(f"{key}: failed independent balance check (limit {limit})")
    if error > limit:
        raise ValueError(f"{key}: infinity norm difference {error} exceeds {limit}")
    return error


def compare(reference, candidate, projects=None):
    hashes = {}
    if projects is None:
        cases = {p.parent.name for p in reference.glob("*/case.py")}
        if cases != {p.parent.name for p in candidate.glob("*/case.py")}:
            raise ValueError("Different installed projects")
    else:
        cases = set()
        seen = set()
        for row in projects:
            name = row["project"]
            if name in seen or not name or "\\" in name or ":" in name or Path(name).as_posix() != name:
                raise ValueError("Duplicate or invalid project path")
            seen.add(name)
            if row["verified"] and row["scope"] == "full":
                cases.add(name)
                hashes[name] = row["case_sha256"]
        if any(n == "." or Path(n).is_absolute() or ".." in Path(n).parts for n in cases):
            raise ValueError("Invalid project path")
    if not cases:
        raise ValueError("No comparable input")
    differences = {}
    for name in sorted(cases):
        fingerprint, actual = (hashlib.sha256((root / name / "case.py").read_bytes()).hexdigest()
                               for root in (reference, candidate))
        if fingerprint != actual or hashes.get(name, fingerprint) != fingerprint:
            raise ValueError(f"{name}: different case.py bytes")
        (units, left), (other_units, right) = (inventory(root, name) for root in (reference, candidate))
        if units != other_units:
            raise ValueError(f"{name}: different field units, location or shape")
        if not left or left.keys() != right.keys():
            raise ValueError(f"{name}: different field, quantity or history inventory")
        try:
            differences[name] = {key: difference(left, right, key) for key in left}
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return differences


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--projects", type=Path, help="Compare verified full runs in an example audit")
    args = parser.parse_args()
    records_to_check = (json.loads(args.projects.read_text(encoding="utf-8"))["projects"]
                        if args.projects else None)
    print(json.dumps(compare(args.reference, args.candidate, records_to_check), indent=2, allow_nan=False))
