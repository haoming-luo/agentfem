# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Describe common physical stations of two adaptive histories, without interpolation.

This report complements the strict inventory comparison. It never promotes
a subset of frames to a full-path pass or treats two frame indices as a time.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


def shared(a, b, *, required=(), first_returned=None):
    """Match accepted times one-to-one to roundoff and require both endpoints."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if any(t.ndim != 1 or not t.size or not np.isfinite(t).all() for t in (a, b)):
        raise ValueError("Invalid time axis.")
    eps = 32 * np.finfo(float).eps * max(1., abs(a[-1]), abs(b[-1]))
    if any(np.any(np.diff(t) <= 2 * eps) for t in (a, b)):
        raise ValueError("Nonmonotone or ambiguous time axis.")
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= eps:
            pairs.append((i, j))
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    # A continuation can start at the checkpoint or its first accepted
    # successor. The reviewer must supply that time, never infer it from b.
    if first_returned is None:
        first_returned = a[0]
    if (not pairs or pairs[0][1] != 0 or not np.isfinite(first_returned)
            or max(abs(a[pairs[0][0]] - first_returned), abs(b[0] - first_returned)) > eps
            or pairs[-1] != (len(a)-1, len(b)-1)):
        raise ValueError("History endpoints differ.")
    for t in required:
        if not any(max(abs(t-a[i]), abs(t-b[j])) <= eps for i, j in pairs):
            raise ValueError(f"Missing shared station at {t}")
    return pairs


def frames(data):
    result = {}
    for key, values in data.items():
        series, index, name = key.split("/", 2)
        if not series.endswith(".xdmf"):
            continue
        result.setdefault((series, int(index)), {})[name] = values
    if len({s for s, _ in result}) != 1:
        raise ValueError("Expected one field series.")
    return [result[key] for key in sorted(result)]


def compare_frames(left, right, required=(), *, first_returned=None, check_fields=False):
    a, b = ([row["time"] for row in side] for side in (left, right))
    pairs = shared(a, b, required=required, first_returned=first_returned)
    if check_fields:
        difference = runpy.run_path(str(Path(__file__).with_name("compare_installed.py")))["difference"]
    peaks = {}
    keys = left[0].keys()
    if not any("/" in k for k in keys) or "points" not in keys:
        raise ValueError("Missing mesh or fields.")
    for frame in (*left, *right):
        if frame.keys() != keys:
            raise ValueError("Field inventory changed.")
        for key, x in frame.items():
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite value in {key}")
            if key == "points":
                # Allow only float64 evaluation roundoff in reference
                # coordinates. The coordinate-keyed connectivity below
                # must still agree exactly.
                eps = 32 * np.finfo(float).eps
                np.testing.assert_allclose(x, left[0][key], atol=eps, rtol=eps)
            elif key != "time" and "/" not in key:
                np.testing.assert_array_equal(x, left[0][key], err_msg="Expected one common reference mesh")
    for i, j in pairs:
        for key in keys:
            if "/" not in key:
                continue
            x, y = left[i][key], right[j][key]
            if x.shape != y.shape:
                raise ValueError(f"{key}: incompatible field shapes.")
            error = difference(left[i], right[j], key) if check_fields else float(np.max(np.abs(x-y)))
            peaks[key] = max(peaks.get(key, 0.), error)
    return dict(frames=[len(a), len(b)], shared=len(pairs), identical_grid=len(pairs)==len(a)==len(b),
                first_reference_index=pairs[0][0], fields_checked=check_fields,
                identical_suffix=len(pairs)==len(a)-pairs[0][0]==len(b),
                stations=[a[i] for i, _ in pairs], max_absolute_difference=peaks)


def report(left, right, required, *, first_returned=None, check_fields=False):
    inventory = runpy.run_path(str(Path(__file__).with_name("compare_installed.py")))["inventory"]
    inputs = runpy.run_path(str(Path(__file__).with_name("audit_installed.py")))["project_inputs"]
    source = inputs(left)
    if not source.get("case.py") or inputs(right) != source:
        raise ValueError("Expected identical project inputs.")
    first, x = inventory(left.parent, left.name)
    second, y = inventory(right.parent, right.name, reference=x)
    if first != second:
        raise ValueError("Different field or history definitions.")
    return compare_frames(frames(x), frames(y), required, first_returned=first_returned, check_fields=check_fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require", type=float, nargs="+", default=[])
    parser.add_argument("--first-returned", type=float, help="Required first output time for a continuation")
    parser.add_argument("--check-fields", action="store_true", help="Apply installed tolerances at every shared time")
    args = parser.parse_args()
    data = report(args.reference, args.candidate, args.require, first_returned=args.first_returned,
                  check_fields=args.check_fields)
    print(json.dumps(data, indent=2, allow_nan=False))
