# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read all three published histories and test a closed uniaxial solution."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from agentfem import results

source = sha256(Path(__file__).with_name("case.py").read_bytes()).hexdigest()
stations = np.arange(101) / 500.0
for path, (travel, wrong) in zip(
    sys.argv[1:], ((0.6, False), (0.3, False), (0.6, True)), strict=True
):
    result = json.loads(Path(path).read_text())
    inputs = result["scientific_inputs"]["record"]
    np.testing.assert_equal(inputs["model"]["sha256"], source)
    np.testing.assert_equal((inputs["travel"], inputs["engineering"]), (travel, wrong))
    np.testing.assert_equal(result["status"], "completed")
    np.testing.assert_equal(result["verification"]["acceptable"], not wrong)
    scores = {item["name"]: item["value"] for item in result["quantity_records"]}
    for key in ("stress", "area"):
        np.testing.assert_equal(0 <= scores[key] <= 0.01, not wrong)
    observations = {}
    for history in results.read_histories(path):
        np.testing.assert_allclose(history.abscissa, stations, rtol=0.0, atol=1e-15)
        np.testing.assert_equal(history.abscissa_name, "load_factor")
        np.testing.assert_equal(history.abscissa_unit, "1")
        observations[history.name] = history.values

    # No FE return mapping: monotone uniaxial Kirchhoff stress is piecewise
    # linear in log stretch, with known endpoints. Compression is not tested.
    uz = np.linspace(0.0, travel, 101)
    axial = 1 + uz / 3.0
    strain = np.log(axial)
    knot = 0.002 if wrong else np.log(1.002)
    end = 0.2 if wrong else np.log(1.2)
    sy, su = (420e6, 618e6) if wrong else (420.84e6, 741.6e6)
    tau = np.interp(strain, [0.0, knot, end], [0.0, sy, su])
    elastic = tau * knot / sy
    plastic = np.maximum(0.0, strain - elastic)
    lateral = np.exp(-0.3 * elastic - 0.5 * plastic)
    mises = tau / (axial * lateral**2)
    reaction = tau / axial  # initial area 1 m²
    F = np.zeros((101, 3, 3))
    F[:, 0, 0] = F[:, 1, 1] = lateral
    F[:, 2, 2] = axial
    S = np.zeros_like(F)
    S[:, 2, 2] = mises
    # Check both published scores against a closed, two-segment reference.
    eeq = plastic + mises * knot / sy
    y, t = np.log(1.002), np.log(1.2)
    reference = np.minimum(
        420.84e6 * eeq / y, 420.84e6 + 320.76e6 * (eeq - y) / (t - y)
    )
    difference = reference - mises
    area2 = 420.84e6 * y + (420.84e6 + 741.6e6) * (t - y)
    np.testing.assert_allclose(
        [scores["stress"], scores["area"]],
        [
            max(abs(difference)) / max(reference),
            abs(np.diff(eeq) @ (difference[:-1] + difference[1:])) / area2,
        ],
        rtol=0.0,
        atol=1.0e-9,
    )
    print(path, scores)
    for name, expected, limit in (
        ("F", F[:, None], 1e-10),
        ("S", S[:, None], 1.0),
        ("PEEQ", plastic[:, None], 1e-10),
        ("uz", uz, 1e-12),
        ("top_force", reaction, 1.0),
        ("base_force", -reaction, 1.0),
        ("mises", mises, 1.0),
        ("peak_PEEQ", plastic, 1e-10),
        ("eeq", eeq, 1e-10),
    ):
        found = observations[name]
        expected_shape = (101, 24, *expected.shape[2:]) if expected.ndim > 1 else (101,)
        np.testing.assert_equal(found.shape, expected_shape)
        delta = np.max(abs(found - expected))
        print(name, found.shape, delta)
        np.testing.assert_allclose(delta, 0.0, rtol=0.0, atol=limit, equal_nan=False)
