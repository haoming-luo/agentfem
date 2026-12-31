# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare two check_cast3m_downloads campaigns, independently of deck acceptance."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools.compare_installed_projects import _changes, _load


def _index(root):
    report = json.loads((root / "receipt.json").read_bytes())
    rows = report["rows"]
    names = {r["case"] for r in rows}
    if not (rows and len(names) == len(rows) == report["passed"] == report["total"]):
        raise ValueError("Expected all downloads to have passed exactly once.")
    index = {}
    for row in rows:
        name = row["case"]
        if not name.replace("-", "_").isidentifier():
            raise ValueError("Invalid project identifier.")
        folder = root / ("AgentFEM-" + name)
        (manifest,) = (folder / "outputs").glob("*/result.json")
        payload = manifest.read_bytes()
        if sha256(payload).hexdigest() != row["result_sha256"]:
            raise ValueError(f"{name}: changed manifest")
        doc = json.loads(payload)
        if not row.get("run") or row["run"] != doc["metadata"]["run"]["run_id"]:
            raise ValueError(f"{name}: wrong run identity")
        if len(doc["verification"]["claims"]) != row["claims"] or not row["claims"]:
            raise ValueError(f"{name}: claim count")
        for item in doc["provenance_seal"]["artifacts"]:
            path = (manifest.parent / item["path"]).resolve()
            if not path.is_relative_to(manifest.parent.resolve()) or (
                sha256(path.read_bytes()).hexdigest() != item["sha256"]
            ):
                raise ValueError(f"{name}: changed artifact")
        index[name] = (folder, manifest.parent, doc)
    return index


def _extra(directory):
    """Include table-only projects and raw checkpoints, with no pickle loading."""
    data = {}
    for file in sorted(directory.rglob("*")):
        key = file.relative_to(directory).as_posix()
        if file.suffix == ".csv":
            with file.open(encoding="utf-8", newline="") as stream:
                header, *rows = csv.reader(stream)
            if not rows or any(len(row) != len(header) for row in rows):
                raise ValueError(f"Empty or ragged table: {key}")
            data[key] = np.asarray(header)
            for i, column in enumerate(zip(*rows, strict=True)):
                try:
                    values = np.asarray(column, dtype=float)
                except ValueError:
                    values = np.asarray(column)
                data[f"{key}:{i}"] = values
        elif file.suffix == ".npz":
            with np.load(file, allow_pickle=False) as archive:
                for entry in archive.files:
                    data[f"{key}:{entry}"] = archive[entry]
        elif file.suffix == ".npy":
            data[key] = np.load(file, allow_pickle=False)
    return data


def _inventory(entry):
    project, directory, doc = entry
    data = _load(project, require_fields=False)
    data["manifest"]["artifacts"] = doc["artifacts"]
    data["supplements"] = _extra(directory)
    declarations, observations = {}, {}
    for claim in doc["verification"]["claims"]:
        item = dict(claim)
        key = item["name"]
        if key in declarations:
            raise ValueError(f"Duplicate verification: {key}")
        observations[key] = np.asarray(item.pop("actual"))
        declarations[key] = item
    data["contracts"] = declarations
    data["observations"] = observations
    return data


def compare(before, after):
    left, right = map(_index, (before, after))
    if left.keys() != right.keys():
        raise ValueError("Project inventory changed.")
    counts, peak, differences = Counter(), Counter(), []
    for case in sorted(left):
        old, new = _inventory(left[case]), _inventory(right[case])
        for kind, group in old.items():
            other = new[kind]
            if group.keys() != other.keys():
                raise ValueError(f"{case}: {kind} inventory changed")
            for key, a in group.items():
                counts[kind] += 1
                route = "arrays" if kind in {"observations", "supplements"} else kind
                for change in _changes(route, key, a, other[key]):
                    if not change:
                        continue
                    if change["issue"] != "values":
                        raise ValueError(f"{case}: {kind} {key} {change['issue']}")
                    data = np.asarray(a[change["component"]] if "component" in change else a)
                    if (data.dtype.kind not in "fc" or change.get("component") == "abscissa"
                            or (kind == "manifest" and key == "frame_times")):
                        raise ValueError(f"{case}: changed integer data or history coordinates: {key}")
                    scale = float(np.max(np.abs(data)))
                    error = change["max_abs"] / max(1.0, scale)
                    label = "iteration" if kind == "histories" and key.startswith("newton_") else kind
                    peak[label] = max(peak[label], error)
                    differences.append(dict(case=case, kind=label, key=key, error=error))
    return dict(projects=len(left), counts=dict(counts), max_scaled=dict(peak), differences=differences,
                passed=all(v <= 1.e-9 for k, v in peak.items() if k != "iteration"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    report = compare(args.before, args.after)
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(int(not report["passed"]))
