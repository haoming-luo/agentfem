# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare trusted installed runs by physical location, not process-local numbering."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import runpy
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np


def ordering(keys):
    if len(set(keys)) != len(keys):
        raise ValueError("Ambiguous mesh locations")
    return sorted(range(len(keys)), key=keys.__getitem__)


def _comparison_limit(scale):
    return 1.e-11 + 1.e-8 * scale


def location_order(xyz, reference=None):
    """Pair unique sites inside the existing coordinate bound, without rounding data."""
    if xyz.ndim != 2 or not xyz.size or not np.isfinite(xyz).all():
        raise ValueError("Invalid mesh locations")
    if reference is None or reference.shape != xyz.shape:
        return ordering(list(map(tuple, xyz)))
    if np.array_equal(xyz, reference):
        return np.arange(len(xyz))

    # Independent decimal rounding can put equal coordinates on opposite
    # sides of a bin and reorder entire columns of a curved mesh.
    from scipy.spatial import cKDTree
    # Translation can dwarf the mesh itself. Bound spatial error by the
    # mesh extent plus coordinate roundoff, capped at the original limit.
    offset = norm(reference)
    extent = norm(np.ptp(reference, axis=0))
    tol = min(_comparison_limit(offset), _comparison_limit(extent) + 8 * np.finfo(float).eps * offset)
    distance, ids = cKDTree(xyz).query(reference, k=2, p=np.inf)
    if np.any(distance[:, 0] > tol):
        raise ValueError("Different mesh locations. Compare with identical input meshes.")
    if np.any(distance[:, 1] <= tol) or len(np.unique(ids[:, 0])) != len(xyz):
        raise ValueError("Ambiguous mesh locations")
    return ids[:, 0]


def fields(path, reference=None):
    grids = ElementTree.parse(path).findall(".//Grid[@GridType='Uniform']")
    if not grids:
        raise ValueError(f"No field frames in {path.name}")
    root = path.parent.resolve()
    for index, grid in enumerate(grids):
        # A long run can have thousands of independent frame files. Keep only
        # this frame's arrays open, including the shared mesh.
        with ExitStack() as opened:
            archives = {}

            def read(node, archives=archives, opened=opened):
                name, key = node.findtext("DataItem").strip().split(":", 1)
                part = Path(name)
                if (part.is_absolute() or "\\" in name or ".." in part.parts
                        or part.suffix != ".h5" or not key.startswith("/")):
                    raise ValueError("Expected local HDF5 reference")
                file = (root / part).resolve(strict=True)
                if not file.is_relative_to(root):
                    raise ValueError("Heavy data outside the result directory")
                if file not in archives:
                    archives[file] = opened.enter_context(h5py.File(file, "r"))
                return archives[file][key][:]

            xyz = read(grid.find("Geometry"))
            t = grid.find("Topology")
            cells = read(t)
            if cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= len(xyz):
                raise ValueError("Invalid connectivity")
            frame = f"{path.name}/{index}"
            anchor = None if reference is None else reference.get(
                frame + "/points", reference.get(f"{path.name}/0/points"))
            nodes = location_order(xyz, anchor)
            # Connectivity and cell fields must use the very same bijection.
            rank = np.empty(len(nodes), dtype=np.int64)
            rank[nodes] = np.arange(len(nodes))
            sites = np.sort(rank[cells], axis=1)
            order = {"Node": nodes, "Cell": ordering(list(map(tuple, sites)))}
            yield frame + "/time", float(grid.find("Time").get("Value"))
            yield frame + "/points", xyz[order["Node"]]
            yield frame + "/" + t.get("TopologyType"), sites[order["Cell"]]
            for field in grid.findall("Attribute"):
                center = field.get("Center")
                data = read(field)
                if len(data) != len(order[center]) or data.dtype.kind != "f" or data.itemsize != 8:
                    raise ValueError("Expected float64 field on the declared support")
                yield f"{frame}/{center}/{field.get('Name')}", data[order[center]]


def material_points(path, reference=None):
    """Match quadrature observations by physical site, independent of cell IDs."""
    with h5py.File(path) as archive:
        for rule, group in archive["rules"].items():
            coordinates = group["coordinates"][:]
            xyz = coordinates.reshape(-1, coordinates.shape[-1])
            key = f"points/{rule}/xyz"
            ids = location_order(xyz, reference.get(key) if reference is not None else None)
            yield key, xyz[ids]
            for name, dataset in group["fields"].items():
                values = dataset[:]
                if values.shape[:2] != coordinates.shape[:2]:
                    raise ValueError(f"Unaligned integration point field {name}")
                yield f"points/{rule}/{name}", values.reshape((len(ids), *values.shape[2:]))[ids]


def elastica_path(histories):
    """Validate every accepted station against the independent beam solution.

    The two Newton drivers can cut back at different loads. Only compare their
    physical endpoints directly, after checking both complete paths.
    """
    reference = runpy.run_path(str(Path(__file__).resolve().parents[1]
                                   / "geometric_elasticity/run_elastica.py"))["reference"]
    row = histories["tip_y_over_L"]
    x, y = np.asarray(row["abscissa"]), np.asarray(row["values"])
    if (x.ndim != 1 or x.shape != y.shape or x.size < 2 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.all(np.diff(x) > 0)):
        raise ValueError("Invalid elastica path")
    np.testing.assert_allclose(x[[0, -1]], [0., 2.], atol=2.e-15, rtol=0.)
    for name in ("newton_residual", "newton_iterations", "increment_size"):
        step = histories[name]
        values = np.asarray(step["values"])
        if values.shape != x[1:].shape or not np.isfinite(values).all() or np.any(values < 0.):
            raise ValueError("Invalid nonlinear diagnostics")
        np.testing.assert_allclose(step["abscissa"], x[1:] / 2., atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(histories["increment_size"]["values"], np.diff(x) / 2.,
                               atol=1.e-14, rtol=0.)
    expected = [reference(a)["y"] for a in x]
    np.testing.assert_allclose(y, expected, rtol=1.e-3, atol=1.e-12)
    return x[[0, -1]], y[[0, -1]]


def periodic_properties(path):
    """Compare the cell separately from any finite-array response in result.json."""
    record = json.loads(path.read_text(encoding="utf-8"))
    rows = record["quantity_records"]
    q = {row["name"]: np.asarray(row["value"]) for row in rows}
    if len(q) != len(rows) or record["status"] != "completed":
        raise ValueError("Incomplete periodic result or duplicate quantity")
    diagnostics = ("equilibrium_relative_errors", "periodic_relative_errors",
                   "hill_mandel_relative_errors", "stiffness_symmetry_error")
    for name in diagnostics:
        error = q[name]
        if not np.isfinite(error).all() or norm(error) >= 1.e-8:
            raise ValueError(f"Failed unit-cell check: {name}")
    stiffness = q["effective_stiffness"]
    if not np.isfinite(stiffness).all() or not np.linalg.eigvalsh(stiffness).min() > 0.:
        raise ValueError("Unstable periodic stiffness")
    compliance = q["compliance"]
    np.testing.assert_allclose(stiffness @ compliance, np.eye(len(stiffness)), rtol=0., atol=1.e-8)
    young = q["young_moduli"]
    nu = q["poisson_ratios"]
    reciprocity = nu / young[:, None]
    np.testing.assert_allclose(reciprocity, reciprocity.T, rtol=1.e-8, atol=1.e-11)
    for row in rows:
        if row["name"] not in diagnostics:
            yield f"periodic/{row['name']}/{row.get('unit')}", row["value"]


def records(result, document, project_name, reference=None):
    if document["status"] != "completed":
        raise ValueError("Incomplete run")
    periodic = result.parent / "periodic_properties.json"
    if periodic.exists() or project_name == "reentrant_honeycomb":
        yield from periodic_properties(periodic)
    outputs = sorted(result.parent.glob("*.xdmf"))
    if document["field_records"] and not outputs:
        raise ValueError("Missing field output")
    for path in outputs:
        yield from fields(path, reference)
    if "integration_points_hdf5" in document["artifacts"]:
        points, = result.parent.glob("*.integration-points.h5")
        yield from material_points(points, reference)
    if "dataset_arrays" in document["artifacts"]:
        with np.load(result.parent / "dataset/arrays.npz", allow_pickle=False) as arrays:
            for key in arrays.files:
                yield "dataset/" + key, arrays[key]
    equilibrium = document.get("metadata", {}).get("static_equilibrium") or {}
    if "normalization_force" in equilibrium:
        yield "scale/force", equilibrium["normalization_force"]
    for row in document["quantity_records"]:
        yield f"quantity/{row['name']}/{row.get('unit')}", row["value"]
    histories = {row["name"]: row for row in document["history_records"]}
    if len(histories) != len(document["history_records"]):
        raise ValueError("Duplicate history")
    if project_name == "geometric_elastic_cantilever":
        x, y = elastica_path(histories)
        yield "elastica/load", x
        yield "elastica/tip_y_over_L", y
        for item in ("newton_residual", "newton_iterations", "increment_size", "tip_y_over_L"):
            del histories[item]
    for row in histories.values():
        name = row["name"]
        yield f"abscissa/{name}/{row.get('abscissa_unit')}", row["abscissa"]
        if name in {"newton_residual", "newton_iterations"}:
            # The nonlinear algorithm may take a different number of iterations.
            if not np.isfinite(row["values"]).all():
                raise ValueError("Invalid nonlinear diagnostics")
            continue
        yield f"history/{name}/{row.get('unit')}", row["values"]


def inventory(root, name, *, reference=None):
    result, = (root / name).glob("outputs/**/result.json")
    document = json.loads(result.read_text(encoding="utf-8"))
    fields = sorted((row["name"], row.get("unit"), row.get("location"), row.get("value_shape"))
                    for row in document["field_records"])
    data = {}
    for key, value in records(result, document, name, reference):
        if key in data:
            raise ValueError(f"{name}: duplicate result key {key}")
        data[key] = value
    histories = sorted((row["name"], row.get("unit"), row.get("abscissa_name"), row.get("abscissa_unit"))
                       for row in document["history_records"])
    return (fields, histories), data


# A residual is the small difference of much larger terms. Check the two
# balances independently against the reference scale in the same units.
_BALANCE_SCALES = {
    "quantity/algebraic_work_balance_error": ("quadratic_system_energy", "equivalent_load_work"),
    "quantity/force_balance_residual": ("external_force_resultant", "reaction_force_resultant"),
    "quantity/energy_balance_error": ("strain_energy", "external_work"),
}
_RELATIVE_BALANCES = {
    "history/heat_balance_relative/1", "history/free_thermal_residual_relative/1",
    "quantity/relative_force_balance_error/1",
}


def norm(values):
    data = np.asarray(values)
    if data.dtype.kind in "iu":
        data = data.astype(float)
    return float(np.max(np.abs(data)))


def difference(left, right, key):
    x, y = np.asarray(left[key]), np.asarray(right[key])
    if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{key}: invalid numerical data")
    if x.dtype.kind in "iu" and y.dtype.kind in "iu":
        if not np.array_equal(x, y):
            raise ValueError(f"{key}: different integer data or connectivity")
        # Identical integer residuals still need the independent physical gates.
        error = 0.
    else:
        error = norm(x - y)
    limit = _comparison_limit(norm(x))
    group, _, entry = key.partition("/")
    name, _, unit = entry.partition("/")
    metric = f"{group}/{name}"
    if metric in _BALANCE_SCALES:
        scale = max(norm(left[f"{group}/{term}/{unit}"]) for term in _BALANCE_SCALES[metric])
        limit = 1.e-11 + 1.e-10 * scale
        if metric == "quantity/force_balance_residual":
            limit = max(limit, 1.e-10 * left.get("scale/force", 0.))
    elif metric in {"quantity/external_force_resultant", "quantity/reaction_force_resultant"}:
        # Self-equilibrated loads can have near-zero resultant.
        limit = max(limit, 1.e-11 * left.get("scale/force", 0.))
    elif metric in {"quantity/relative_residuals", "quantity/equilibrium_residuals",
                    "quantity/arc_constraint_errors", "quantity/relative_energy_error"}:
        if max(norm(x), norm(y)) > 1.e-8:
            raise ValueError(f"{key}: independent residual exceeds 1e-8")
        limit = 1.e-8
    elif metric == "quantity/euler_relative_error":
        if max(norm(x), norm(y)) > .01:
            raise ValueError("First critical factor outside Euler tolerance")
        limit = 1.e-8
    elif metric == "history/energy_balance_error" and f"history/total_mechanical_energy/{unit}" in left:
        # Explicit integration has nonzero time discretization error. Scale
        # its cross-host subtraction by the work and energy, not the defect.
        scale = max(norm(left[f"history/{term}/{unit}"])
                    for term in ("external_work", "total_mechanical_energy"))
        limit += 1.e-10 * scale
    elif (group == "history" and "abscissa/increment_size/1" in left
          and name not in {"load_factor", "increment_size"}):
        # A converged equilibrium path includes the nonlinear stopping error.
        limit = 1.e-11 + 1.e-7 * norm(x)
    elif key.endswith("/Cell/SQ"):
        # The shell control uses an absolute floor for zero transverse shear.
        limit = 1.e-10 + 1.e-8 * norm(x)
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
    manifests = {}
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
                if "input_sha256" in row:
                    manifests[name] = row["input_sha256"]
        if any(n == "." or Path(n).is_absolute() or ".." in Path(n).parts for n in cases):
            raise ValueError("Invalid project path")
    if not cases:
        raise ValueError("No comparable input")
    differences = {}
    if manifests:
        project_inputs = runpy.run_path(str(Path(__file__).with_name("audit_installed.py")))["project_inputs"]
    for name in sorted(cases):
        if name in manifests and any(project_inputs(root / name) != manifests[name]
                                     for root in (reference, candidate)):
            raise ValueError(f"{name}: different project inputs")
        fingerprint, actual = (hashlib.sha256((root / name / "case.py").read_bytes()).hexdigest()
                               for root in (reference, candidate))
        if fingerprint != actual or hashes.get(name, fingerprint) != fingerprint:
            raise ValueError(f"{name}: different case.py bytes")
        try:
            units, left = inventory(reference, name)
            other_units, right = inventory(candidate, name, reference=left)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if units != other_units:
            raise ValueError(f"{name}: different field units, location or shape")
        if not left or left.keys() != right.keys():
            raise ValueError(f"{name}: different field, quantity or history inventory")
        try:
            # Validate discretization before interpreting differences in derived properties.
            for key in left:
                if key.endswith("/points") and np.shape(left[key]) != np.shape(right[key]):
                    raise ValueError(f"{key}: different mesh sizes {np.shape(left[key])} vs "
                                     f"{np.shape(right[key])}. Compare with identical input meshes.")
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
