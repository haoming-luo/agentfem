# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read saved motions independently; reconstruct stress without UFL or AgentFEM."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def recover(x, u, solid, wrong):
    """Fit the actual affine motion; allow no hidden nonuniformity."""
    dim = 3 if solid else 2
    F = np.eye(3)
    gradient = np.linalg.lstsq(x[:, :dim], u[:, :dim], rcond=None)[0]
    np.testing.assert_allclose(x[:, :dim] @ gradient, u[:, :dim], rtol=0., atol=1.e-10)
    F[:dim, :dim] += gradient.T
    if not solid:
        F[2, 2] = 1./np.linalg.det(F[:2, :2])
    J = np.linalg.det(F)
    if J <= 0:
        raise ValueError("Orientation changed")
    # Principal Cauchy stresses of W=c1*(I1bar-3)+c2*(I2bar-3).
    axes, stretches, _ = np.linalg.svd(F)
    squared = stretches**2 / J**(2/3)
    c1, c2 = (186400., 0.) if wrong else (183000., 3400.)
    stresses = 2/J * (c1*squared - c2/squared)
    stress = (axes*stresses) @ axes.T
    if solid:
        stress += np.eye(3) * (2.e10*(J-1.) - np.trace(stress)/3.)
    else:
        stress -= np.eye(3)*stress[2, 2]
    return F, stress


def check(path):
    case, _, variant = path.name.partition("-")
    solid, wrong = case == "solid", variant == "wrong"
    result = json.loads((path/"result.json").read_text())
    hist = {r["name"]: r for r in result["history_records"]}
    failed = {c["name"] for c in result["verification"]["claims"] if c["status"] != "passed"}
    axis = {"tension": (1, 1), "solid": (2, 2), "biaxial": (0, 0), "shear": (0, 1)}[case]
    pairs = ["xx", "yy", "xy"] + (["zz", "xz", "yz"] if solid else [])
    if bool(failed) != wrong or (case == "shear" and wrong and failed != {"max_error_Sxx", "max_error_Syy"}):
        raise ValueError(f"Unexpected verdict for {path.name}: {failed}")
    times = np.arange(21)/2
    components = [("xyz".index(a), "xyz".index(b)) for a, b in pairs]
    for key in pairs:
        np.testing.assert_array_equal(hist["S"+key]["abscissa"], times)
    recovered = []
    with h5py.File(path/"motion.h5") as data:
        x = data["Mesh/ReferenceGeometry"][:]
        frames = data["Frames"]
        if len(frames) != len(times):
            raise ValueError("Incomplete time series")
        for t, frame in zip(times, frames.values()):
            np.testing.assert_equal(frame.attrs["coordinate"], t)
            F, stress = recover(x, frame["Point/U"][:], solid, wrong)
            s = t/10 * (.5 if variant == "half" else 1.)
            expected = (1. if axis[0] == axis[1] else 0.) + (10 if case == "biaxial" else 3)*s
            np.testing.assert_allclose(F[axis], expected, rtol=0., atol=1.e-10)
            if case == "biaxial":
                np.testing.assert_allclose(F[1, 1], 1.+2*s, rtol=0., atol=1.e-10)
            recovered.append([stress[ij] for ij in components])
    reported = np.array([hist["S"+k]["values"] for k in pairs]).T
    # The solid recovers a pressure from det(F)-1 scaled by 20 GPa.
    # This checks round-trip precision; the original analytical gates still apply.
    np.testing.assert_allclose(recovered, reported, rtol=0., atol=.001)
    return dict(id=path.name, rejected=sorted(failed),
                max_readback_Pa=float(np.max(np.abs(reported-recovered))),
                max_deck_error=max(r["value"] for r in result["quantity_records"]),
                end_Pa=dict(zip(pairs, reported[-1])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="outputs/rubber_paths")
    root = parser.parse_args().root
    runs = [check(root/(case+suffix)) for case in ("solid", "tension", "biaxial", "shear")
            for suffix in ("", "-half", "-wrong")]
    print(json.dumps(runs, allow_nan=False, indent=2))
