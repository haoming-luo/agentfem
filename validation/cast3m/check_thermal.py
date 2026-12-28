# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reopen T3/T4 fields, compare with continuum solutions and altered inputs."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from validation.thermal_accuracy.reference import rect, rod


def read(root, label, times, point, cells, rejected):
    path = root/label
    result = json.loads((path/"result.json").read_text())
    failed = [c["name"] for c in result["verification"]["claims"] if c["status"] != "passed"]
    if failed != rejected:
        raise ValueError(f"{label}: unexpected verdict {failed}")
    with h5py.File(path/result["artifacts"]["fields_hdf5"]) as f:
        xyz = f["Mesh/ReferenceGeometry"][:]
        np.testing.assert_equal(f["Mesh/Topology"].shape, cells)
        at, = np.flatnonzero(np.linalg.norm(xyz[:, :2]-point, axis=1) < 1.e-12)
        frames = list(f["Frames"].values())
        np.testing.assert_array_equal([frame.attrs["coordinate"] for frame in frames], times)
        values = np.stack([frame["Point/Temperature"][:] for frame in frames])-273.15
    if not np.isfinite(values).all():
        raise ValueError("Non-finite temperature")
    data = dict(id=label, rejected=failed, value=float(values[-1, at]))
    return result, xyz, values, at, data


def plate(root):
    for label, factor in (("base", 1.), ("half", .5), ("wrong", 1.)):
        wrong = label == "wrong"
        result, xyz, T, at, data = read(root, label, [0.], (.6, .2), (15, 8), ["T4"] if wrong else [])
        np.testing.assert_allclose(T[0, at], result["quantity_records"][0]["value"], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(T[:, abs(xyz[:, 1]) < 1.e-12], factor*100., rtol=0., atol=1.e-10)
        if wrong:
            np.testing.assert_allclose(T[0], 100.*(1.-xyz[:, 1]/(1.+52./750.)), atol=1.e-9, rtol=0.)
        else:
            np.testing.assert_allclose(T[0, at], factor*rect(), rtol=.05)
            if label == "base":
                baseline = T
            else:
                np.testing.assert_allclose(T, .5*baseline, rtol=0., atol=1.e-9)
        yield data


def bar(root):
    t = np.arange(33)
    analytical = rod(t)
    for name, cells in (("quad10", (10, 4)), ("tri12", (20, 3)), ("q813", (20, 8)), ("p214", (20, 6))):
        for variant in ("", "half", "wrong"):
            wrong = variant == "wrong"
            label = "full-"+(variant+name[-2:] if variant else name)
            result, xyz, T, at, data = read(root, label, t, (.08, 0.), cells, ["temperature"] if wrong else [])
            history = {h["name"]: np.asarray(h["values"]) for h in result["history_records"]}
            np.testing.assert_allclose(T[:, at], history["probe"]-273.15, rtol=0., atol=1.e-9)
            supports = np.stack([history["left"], history["right"]])
            rate = supports.sum(axis=0)
            balance = np.diff(history["thermal_content"])-rate[1:]
            np.testing.assert_allclose(balance, 0., rtol=0., atol=1.e-6)
            np.testing.assert_allclose(rate[1:], history["heat_balance_residual"][1:], rtol=0., atol=1.e-6)
            amplitude = 50. if variant == "half" else 100.
            np.testing.assert_allclose(T[:, abs(xyz[:, 0]) < 1.e-12], 0., atol=1.e-9)
            edge = T[:, abs(xyz[:, 0]-.1) < 1.e-12]
            np.testing.assert_allclose(edge-amplitude*np.sin(t[:, None]*np.pi/40.), 0., atol=1.e-9)
            if not variant:
                baseline, rates = T, supports
            elif variant == "half":
                np.testing.assert_allclose(T, .5*baseline, rtol=0., atol=1.e-9)
                np.testing.assert_allclose(supports, .5*rates, rtol=0., atol=1.e-7)
            diff = T[:, at]-analytical*amplitude/100.
            if (abs(diff[-1]) > .05*analytical[-1]*amplitude/100.) != wrong:
                raise ValueError("Independent analytical gate disagrees")
            data.update(max_balance_W_m=float(np.max(np.abs(balance))),
                        max_profile_diff_K=float(np.max(abs(diff))))
            yield data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bar_root", type=Path)
    parser.add_argument("plate_root", type=Path)
    args = parser.parse_args()
    print(json.dumps([*bar(args.bar_root), *plate(args.plate_root)], indent=2, allow_nan=False))
