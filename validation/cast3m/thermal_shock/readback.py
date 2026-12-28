# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reopen both edges of every saved field and compare three matched runs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import h5py
import numpy as np


def read(path, deck, control):
    result = json.loads((path / "result.json").read_text())
    metadata = result["metadata"]
    if (metadata["run"]["run_id"] != path.name or result["status"] != "completed"
            or metadata["source_sha256"] != hashlib.sha256(deck.read_bytes()).hexdigest()
            or metadata["half_swing"] != (control == "half")
            or metadata["insulated"] != (control == "zero")):
        raise ValueError(f"{path.name}: wrong input or control")
    full = metadata["full"]
    dt, stop, limit = (25, 2300, .01) if full else (50, 700, .015)
    clock = np.arange(0, stop+1, dt)
    xdmf = ElementTree.parse(path/"temperature.xdmf")
    np.testing.assert_array_equal([float(t.attrib["Value"]) for t in xdmf.iter("Time")], clock)
    # Reconstruct positions by interval endpoints rather than field DOF order.
    radius = 1.e-3*np.r_[1994., 1995.5:2014.:1., 2015.5, 2018.5, 2021.5,
                          2026.5, 2031.5:2202.:10.]
    histories = {h["name"]: np.array(h["values"]) for h in result["history_records"]}
    for h in result["history_records"]:
        if h["name"] in ("radial_profile", "heat_in", "storage"):
            profile = h["name"] == "radial_profile"
            np.testing.assert_equal(h["unit"], "K" if profile else "J")
            np.testing.assert_array_equal(h["abscissa"], clock if profile else clock[1:])
    profiles = histories["radial_profile"]
    heat = histories["heat_in"]
    with h5py.File(path/"temperature.h5") as saved:
        np.testing.assert_equal(saved["Mesh/Topology"].shape, (41, 4))
        np.testing.assert_equal(len(saved["Frames"]), clock.size)
        np.testing.assert_equal(profiles.shape, (clock.size, 42))
        for j, expected in enumerate(profiles):
            frame = saved[f"Frames/{j:04d}"]
            points = frame["Geometry"][:]
            index = np.lexsort((points[:, 0], points[:, 1] > .0025))
            np.testing.assert_allclose(points[index, 0], np.tile(radius, 2), atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(points[index, 1], np.repeat([0., .005], 42), atol=1.e-12)
            np.testing.assert_allclose(frame["Point/Temperature"][:][index],
                                       np.tile(expected, 2), atol=1.e-9, rtol=0.)
    if not np.isfinite(profiles).all() or not np.isfinite(heat).all():
        raise ValueError("Non-finite temperature or heat")
    imbalance = float(np.max(abs(histories["storage"]-heat)))
    if imbalance > 1.e-7*max(1., max(abs(heat))):
        raise ValueError("Heat ledger failed")
    metrics = {"run": path.name, "frames": len(clock), "heat_in_J": float(sum(heat)),
               "max_imbalance_J": imbalance, "end_inner_C": float(profiles[-1, 0]-273.15)}
    expected_status = {"energy": "passed"}
    if control != "half":
        stations = {}
        text = deck.read_text(encoding="latin-1")
        for i, t in enumerate([300, 700, 1100, 2300], 1):
            if t > stop:
                break
            parts = re.findall(rf"TRI{i}[AB]=PROG([^;]+);", text)
            values = np.array(" ".join(parts).split(), dtype=float)
            np.testing.assert_equal(values.shape, (42,))
            error = np.abs((profiles[t//dt]-273.15)/values-1.)
            if (float(error.mean()) < limit) != (control == "base"):
                raise ValueError(f"Unexpected profile outcome at {t} s")
            expected_status[f"profile_{t}"] = "passed" if control == "base" else "failed"
            stations[t] = [float(error.mean()), float(error.max())]
        metrics["mean_and_max_relative"] = stations
    claims = result["verification"]["claims"]
    np.testing.assert_equal({c["name"]: c["status"] for c in claims}, expected_status)
    return profiles, heat, metrics


def compare(deck, base, half, zero):
    field, heat, primary = read(base, deck, "base")
    shifted, smaller, changed = read(half, deck, "half")
    static, none, omitted = read(zero, deck, "zero")
    np.testing.assert_equal(field.shape, shifted.shape)
    np.testing.assert_equal(field.shape, static.shape)
    np.testing.assert_allclose(static, 560.15, atol=1.e-9, rtol=0.)
    np.testing.assert_equal(none, np.zeros_like(heat))
    if not (heat[0] > 0 > heat[-1] and np.all(heat*smaller > 0.)
            and np.all(abs(smaller) < abs(heat))
            and np.all(field[-1] < shifted[-1]) and np.all(shifted[-1] < 560.15)):
        raise ValueError("Wrong heat direction, amplitude or final cooling order")
    return {"deck": deck.name, "baseline": primary, "half_swing": changed, "insulated": omitted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("deck", "base", "half", "zero"):
        parser.add_argument(key, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), allow_nan=False))
