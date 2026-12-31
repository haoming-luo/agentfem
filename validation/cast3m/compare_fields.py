# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Audit same-layout integration-point archives, not physical accuracy.

Run from the checkout: python -m validation.cast3m.compare_fields BASE NEW
Only runs named in runs.json belong to a batch; probes may live alongside it.
The migration bound is max|new-old| / max(1, max|old|) <= 1e-9 per dataset.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from tools.compare_installed_projects import _numeric

_LIMIT = 1.e-9


def _runs(root):
    runs = {}
    for manifest in sorted(root.rglob("runs.json")):
        # References are relative to the containing batch, not the machine
        # that wrote the original result. Never guess between two matches.
        parents = [p for p in manifest.parents if p.is_relative_to(root)]
        entries = json.loads(manifest.read_bytes())["runs"]
        if not entries:
            raise ValueError(f"empty manifest: {manifest.relative_to(root)}")
        for row in entries:
            rel = Path(row["result"]) if "result" in row else Path(row["path"]) / "result.json"
            if rel.is_absolute() or ".." in rel.parts or rel.name != "result.json":
                raise ValueError("invalid result reference")
            matches = [p / rel for p in parents if (p / rel).is_file()]
            if len(matches) != 1 or not matches[0].resolve().is_relative_to(root):
                raise ValueError(f"missing or ambiguous result: {rel}")
            result = matches[0]
            run = result.parent.relative_to(root)
            if run in runs or row["exit"] != 0:
                raise ValueError(f"duplicate or failed run: {run}")
            payload = result.read_bytes()
            if "result_sha256" in row and sha256(payload).hexdigest() != row["result_sha256"]:
                raise ValueError(f"result digest mismatch: {run}")
            record = json.loads(payload)
            if record["status"] != "completed":
                raise ValueError(f"incomplete result: {run}")
            # A single run may publish several separately named domains.
            files = {k: v for k, v in record["artifacts"].items()
                     if k.endswith("integration_points_hdf5") or v.endswith(".integration-points.h5")}
            actual = {p.relative_to(result.parent).as_posix()
                      for p in result.parent.rglob("*.integration-points.h5")}
            if (set(files.values()) != actual or len(files) != len(actual)
                    or (not files and record.get("metadata", {}).get("integration_point_output"))):
                raise ValueError(f"missing, duplicate or undeclared point file: {run}")
            runs[run] = files
    return runs


def _inventory(archive):
    datasets = {}
    metadata = {"/": dict(archive.attrs)}

    def collect(name, obj):
        metadata[name] = dict(obj.attrs)
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj

    archive.visititems(collect)
    return datasets, metadata


def compare(reference, candidate):
    roots = reference.resolve(), candidate.resolve()
    left, right = map(_runs, roots)
    if not any(left.values()):
        raise ValueError("no declared integration-point archives")
    for run in sorted(left.keys() | right.keys()):
        if left.get(run) != right.get(run):
            raise ValueError(f"run or point inventory mismatch: {run}")
    files = [run / path for run, points in left.items() for path in points.values()]
    count = 0
    changes = []
    for file in sorted(files):
        if any(not (root / file).resolve().is_relative_to(root) for root in roots):
            raise ValueError(f"external point file: {file}")
        with h5py.File(roots[0] / file) as a, h5py.File(roots[1] / file) as b:
            (old, meta), (new, other) = _inventory(a), _inventory(b)
            if not old or old.keys() != new.keys() or meta != other:
                raise ValueError(f"archive inventory or metadata mismatch: {file}")
            for name, dataset in old.items():
                key = f"{file.as_posix()}:/{name}"
                x, y = dataset[()], new[name][()]
                if not np.size(x) or dataset.dtype.kind not in "iufc":
                    raise ValueError(f"invalid dataset: {key}")
                count += 1
                diff = _numeric(x, y, check_dtype=True)
                if not diff:
                    continue
                if diff["issue"] != "values" or dataset.dtype.kind not in "fc":
                    raise ValueError(f"{diff['issue']}: {key}")
                ratio = diff["max_abs"] / max(1., float(np.max(np.abs(x))))
                changes.append({"dataset": key, "max_abs": diff["max_abs"], "scaled": ratio})
    peak = max((r["scaled"] for r in changes), default=0.)
    return {"scope": "integration_point_migration_only", "limit": _LIMIT,
            "runs": len(left), "files": len(files), "datasets": count,
            "equal_datasets": count - len(changes), "changes": changes,
            "max_scaled": peak, "passed": peak <= _LIMIT}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(args.reference, args.candidate)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        report = {"passed": False, "error": str(exc) if type(exc) is ValueError else type(exc).__name__}
    print(json.dumps(report, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
