# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read saved LU temperatures independently of the generating project and DOF order."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def read(path, label, dimension):
    with h5py.File(path / f"{label}.h5") as data:
        cells = data["Mesh/Topology"][()]
        points = data["Frames/0000/Geometry"][()]
        values = data["Frames/0000/Point/Temperature"][()]
    width = (9 if dimension == 2 else 10) if label == "QUAF" else 4
    if (points.shape != (values.size, 3) or values.shape != (len(points),)
            or not len(cells) or cells.shape != (len(cells), width)
            or cells.dtype.kind not in "iu"
            or not np.array_equal(np.unique(cells), np.arange(len(points)))
            or not np.all(np.isfinite(points)) or not np.all(np.isfinite(values))):
        raise ValueError(f"Invalid {label} temperature mesh.")
    return cells, points, values


def reference(xyz, dimension, quadratic):
    # Invert the spatial map with Rodrigues' formula in both dimensions.
    axis = np.array([0., 0., 1.]) if dimension == 2 else np.array([-1., 1., 1.]) / np.sqrt(3.)
    origin = np.sqrt([2., 3., 0. if dimension == 2 else 5.]) * [1, -1, 1]
    r = xyz - origin
    angle = np.deg2rad(np.sqrt(360.))
    c, s = np.cos(angle), np.sin(angle)
    local = r*c - np.cross(axis, r)*s + (r @ axis)[:, None]*axis*(1.-c)
    linear = local @ np.abs(origin) + np.sqrt(1.5)
    if not quadratic:
        return linear
    return linear + np.sqrt(2*dimension+1) * local[:, 0] * local[:, 1]


def check(dimension, baseline, shifted, omitted):
    report = {}
    for label in (("LINE", "MACR", "QUAF") if dimension == 2 else ("LINE", "QUAF")):
        topology, points, values = read(baseline, label, dimension)
        errors = {}
        for role, path in (("baseline", baseline), ("shifted", shifted), ("omitted", omitted)):
            cells, xyz, temperature = read(path, label, dimension)
            if not np.array_equal(topology, cells) or not np.array_equal(points, xyz):
                raise ValueError(f"{label} geometry or ordering changed.")
            rhs = reference(xyz, dimension, label == "QUAF" and role != "omitted")
            if role == "shifted":
                rhs += 2. - np.sqrt(1.5)
            rms = float(np.sqrt(np.mean((temperature-rhs)**2)))
            if not rms < 1.e-14:
                raise ValueError(f"{role} {label} field RMS {rms} outside the strict limit.")
            errors[role] = rms
            if role == "omitted":
                peak = np.max(abs(temperature-values))
                target = np.sqrt(2*dimension+1) if label == "QUAF" else 0.
                np.testing.assert_allclose(peak, target, rtol=0., atol=1.e-13)
        report[label] = {"nodes": len(values), "elements": len(topology), "nodal_rms": errors}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dimension", type=int, choices=(2, 3))
    for key in ("baseline", "shifted", "omitted"):
        parser.add_argument(key, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), allow_nan=False))
