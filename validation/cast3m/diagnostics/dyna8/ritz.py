# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent strong-axis cantilever estimates; optionally audit a saved DYNA8 run."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss, legint, legval


L, WIDTH, DEPTH = 10.0, 1.0, 2.0  # metres; deflection along Z
E, NU, RHO = 2.1e11, 0.30, 7800.0
AREA = WIDTH * DEPTH
I = WIDTH * DEPTH**3 / 12
KGA = (5 / 6) * E / (2 * (1 + NU)) * AREA


def bending_hz(terms, *, shear, rotary):
    """First two frequencies with independent Legendre curvature and optional shear."""
    # xi = 2x/L - 1. Integration from the clamp enforces theta(0) = w(0) = 0.
    # theta' = curvature; w' = theta + shear strain. Free-end conditions are natural.
    xi, weights = leggauss(terms + 2)  # exact through degree 2*terms + 3
    dx = weights * L / 2
    angle = legint(np.eye(terms), lbnd=-1, scl=L / 2)
    deflection = legint(angle, lbnd=-1, scl=L / 2)
    theta = legval(xi, angle).T
    w = legval(xi, deflection).T

    # Orthogonality gives diagonal stiffness. The shear part of w integrates
    # its own coefficients once, using the same basis as the section angle.
    norms = L / (2 * np.arange(terms) + 1)
    stiffness = E * I * norms
    if shear:
        stiffness = np.r_[stiffness, KGA * norms]
        w = np.column_stack((w, theta))
        theta = np.column_stack((theta, np.zeros_like(theta)))
    mass = RHO * AREA * ((w.T * dx) @ w)
    if rotary:
        mass += RHO * I * ((theta.T * dx) @ theta)

    # Eigenvalues of K^(-1/2) M K^(-1/2) are 1/omega^2. This also handles
    # massless rotations without adding fictitious inertia in the shear-only test.
    scale = 1 / np.sqrt(stiffness)
    inverse = np.linalg.eigvalsh(scale[:, None] * mass * scale)
    return 1 / (2 * np.pi * np.sqrt(inverse[-1:-3:-1]))


def check_saved(run):
    """Check the actual band order and identify branches from the stored tip field."""
    record = json.loads((run / "result.json").read_text(encoding="utf-8"))
    values = {q["name"]: q["value"] for q in record["quantity_records"]}
    hz = np.asarray(values["blind"])
    bands = [np.flatnonzero((hz > a) & (hz <= a + 50)) for a in (0, 50, 100)]
    selected = np.concatenate([ids[:2] for ids in bands])
    np.testing.assert_equal([len(ids) for ids in bands], [2, 3, 2])
    np.testing.assert_equal(selected + 1, [1, 2, 3, 4, 6, 7])
    np.testing.assert_equal(selected + 1, values["selected_indices"])
    targets = np.array([8.391, 16.78, 52.52, 59.75, 105.0, 129.6])
    actual = hz[selected]
    np.testing.assert_equal(actual, [values[f"f{i}"] for i in range(1, 7)])
    passed = np.abs(actual - targets) / targets < 0.01
    np.testing.assert_equal(passed, [True, False, False, False, False, False])
    claims = record["verification"]["claims"]
    np.testing.assert_equal([claim["expected"] for claim in claims], targets)
    np.testing.assert_equal([claim["actual"] for claim in claims], actual)
    np.testing.assert_equal([claim["status"] == "passed" for claim in claims], passed)

    modes = np.loadtxt(run / "modes.csv", delimiter=",", skiprows=1)
    tip = modes[np.isclose(modes[:, 0], L), 3:].reshape(8, 3, len(hz))
    mean = np.abs(tip.mean(axis=0))
    # Modes 2 and 5 translate in Z; mode 6 translates in X. A torsional
    # mode can have zero mean translation, so also require a dominant signal.
    for pole, axis in ((2, 2), (5, 2), (6, 0)):
        movement = mean[:, pole - 1]
        peak = np.abs(tip[:, :, pole - 1]).max()
        if not movement[axis] > 0.5 * peak:
            raise ValueError(f"Unexpected tip displacement for pole {pole}.")
        np.testing.assert_equal(movement.argmax(), axis)
        print(f"Pole {pole}: {hz[pole - 1]:.6f} Hz, mean tip motion along {'XYZ'[axis]}")
    print(f"Band slots: {selected + 1}; strict 1% checks passed: {passed.sum()}/6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="saved run directory")
    args = parser.parse_args()
    print("Strong-axis bending [Hz]         first       second")
    for label, shear, rotary in (
        ("Euler-Bernoulli", False, False),
        ("Rotary inertia only", False, True),
        ("Shear only", True, False),
        ("Shear + rotary inertia", True, True),
    ):
        low = bending_hz(10, shear=shear, rotary=rotary)
        high = bending_hz(16, shear=shear, rotary=rotary)
        np.testing.assert_allclose(low, high, rtol=1e-8, atol=0)
        if not (shear or rotary):
            # First positive roots of cos(beta) cosh(beta) = -1.
            beta = np.array([1.875104068711961, 4.694091132974174])
            exact = beta**2 * np.sqrt(E * I / (RHO * AREA)) / (2 * np.pi * L**2)
            np.testing.assert_allclose(high, exact, rtol=1e-11, atol=0)
        print(f"{label:28s}{high[0]:10.6f}   {high[1]:10.6f}")
    if args.run:
        check_saved(args.run)
