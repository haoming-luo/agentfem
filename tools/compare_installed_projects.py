# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare two retained check_installed_projects directories without solving.

Report exact differences, not tolerances or scientific acceptance. Relative L2
uses the entire reference array and is unavailable at zero reference norm.
Only relative identifiers and differences are published, never payloads.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path, PureWindowsPath
from xml.etree import ElementTree

import h5py
import numpy as np


def _xml(node):
    # Keep hierarchy: moving an Attribute/DataItem to another frame matters.
    return node.tag, node.attrib, (node.text or "").strip(), tuple(map(_xml, node))


def _load(project, *, require_fields=True):
    (manifest,) = (project / "outputs").glob("*/result.json")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    saved = record["metadata"].get("field_output", {})
    data = {"manifest": {
        "status": record["status"], "trust_level": record["trust_level"],
        "frame_times": saved.get("frame_times"), "frame_count": saved.get("frame_count"),
    }}
    for kind, key in (("quantities", "quantity_records"), ("histories", "history_records"),
                      ("fields", "field_records")):
        data[kind] = {}
        for row in record[key]:
            name = row["name"]
            if not name or name in data[kind] or Path(name).is_absolute() or PureWindowsPath(name).drive:
                raise ValueError("Invalid observable identifier")
            # Artifact paths and provenance are installation-specific.
            data[kind][name] = ({k: row.get(k) for k in ("unit", "location", "value_shape")}
                                if kind == "fields" else row)
    directory = manifest.parent
    data["xdmf"] = {p.relative_to(directory).as_posix(): _xml(ElementTree.parse(p).getroot())
                    for p in directory.rglob("*.xdmf")}
    data["arrays"] = {}
    for path in directory.rglob("*.h5"):
        def collect(key, obj, file=path.relative_to(directory).as_posix()):
            if isinstance(obj, h5py.Dataset):
                data["arrays"][f"{file}:/{key}"] = obj[()]
        with h5py.File(path, "r") as archive:
            archive.visititems(collect)
    if require_fields and (not data["arrays"] or not data["xdmf"]):
        raise ValueError("Missing field archive")
    return data


def _numeric(left, right, *, check_dtype=False):
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        return {"issue": "shape"}
    if check_dtype and a.dtype != b.dtype:
        return {"issue": "dtype"}
    if a.dtype.kind not in "biufc" or b.dtype.kind not in "biufc":
        return {} if check_dtype and np.array_equal(a, b) else {"issue": "nonnumeric"}
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"issue": "nonfinite"}
    if np.array_equal(a, b):
        return {}
    # Integer differences must survive both unsigned wrap and float64 rounding.
    dtype = np.result_type(a, b, np.float64)
    x = a.astype(dtype)
    with np.errstate(over="raise", invalid="raise"):
        if a.dtype.kind in "iu" and b.dtype.kind in "iu":
            delta = np.abs(np.asarray(np.subtract(b, a, dtype=object), dtype=float))
        else:
            delta = np.abs(b.astype(dtype) - x)
        scale = np.max(np.abs(x))
        relative = None if scale == 0 else float(
            np.linalg.norm(delta / scale) / np.linalg.norm(x / scale))
        if relative is not None and not np.isfinite(relative):
            return {"issue": "metric_overflow"}
    return {"issue": "values", "max_abs": float(delta.max()), "relative_l2": relative}


def _changes(kind, name, a, b):
    if kind == "arrays":
        yield _numeric(a, b, check_dtype=True)
    elif kind in ("quantities", "histories"):
        keys = ("value",) if kind == "quantities" else ("abscissa", "values")
        for key in keys:
            delta = _numeric(a[key], b[key])
            if delta:
                yield {"component": key, **delta}
        for key in sorted((a.keys() | b.keys()) - set(keys)):
            if key not in a or key not in b or a[key] != b[key]:
                yield {"issue": key}
    elif kind == "manifest" and name == "status" and (a != "completed" or b != "completed"):
        yield {"issue": "not_completed"}
    elif kind == "manifest" and name == "frame_times" and a is not None and b is not None:
        yield _numeric(a, b)
    elif a != b:
        yield {"issue": "changed"}


def compare(reference, candidate):
    left, right = ({p.parent.relative_to(root).as_posix(): p.parent
                    for p in root.rglob("agentfem.toml")} for root in (reference, candidate))
    counts = Counter(projects=0, equal_projects=0)
    differences = []
    if not left and not right:
        differences.append({"issue": "empty_inventory"})
    for project in sorted(left.keys() | right.keys()):
        counts["projects"] += 1
        if project not in left or project not in right:
            differences.append({"project": project, "issue": "added" if project in right else "removed"})
            continue
        start = len(differences)
        try:
            original, current = _load(left[project]), _load(right[project])
            for kind, a in original.items():
                b = current[kind]
                for name in sorted(a.keys() | b.keys()):
                    counts[kind] += 1
                    if name not in a or name not in b:
                        changes = [{"issue": "added" if name in b else "removed"}]
                    else:
                        changes = [item for item in _changes(kind, name, a[name], b[name]) if item]
                    counts["equal_" + kind] += int(not changes)
                    differences.extend({"project": project, "kind": kind, "name": name, **change}
                                       for change in changes)
        except (OSError, ValueError, TypeError, KeyError, AttributeError,
                ElementTree.ParseError, ArithmeticError) as exc:
            differences.append({"project": project, "issue": "invalid_data", "error": type(exc).__name__})
        counts["equal_projects"] += int(len(differences) == start)
    return {"scope": "saved_outputs_only_not_scientific_validation",
            "counts": dict(counts), "differences": differences}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    report = compare(args.reference, args.candidate)
    print(json.dumps(report, allow_nan=False))
    return int(bool(report["differences"]))


if __name__ == "__main__":
    raise SystemExit(main())
