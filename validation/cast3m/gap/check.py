# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent, one-dimensional check of both bars without AgentFEM."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

times = np.array([*range(0, 81, 5), *range(81, 100), *range(100, 151, 5)])
h = 0.01
m = np.zeros((21, 21))
k = np.zeros_like(m)
for j in range(0, 20, 2):
    m[j : j + 3, j : j + 3] += h / 30 * np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]])
    k[j : j + 3, j : j + 3] += (
        14.6 / (7800 * 460 * 3 * h) * np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]])
    )


def bar(start):
    temperature = np.zeros((47, 21))
    for n in range(start, len(times) - 1):
        a = m + (times[n + 1] - times[n]) * k
        rhs = (m @ temperature[n]) - 480 * a[:, 0]
        temperature[n + 1, 0] = 480
        temperature[n + 1, 1:-1] = np.linalg.solve(a[1:-1, 1:-1], rhs[1:-1])
    # sigma_xx=0; eps_yy=eps_zz=0. Integrate the chordal thermal strain.
    integral = h * (temperature[:, 2:-1:2].sum(axis=1) + temperature[:, 0] / 2)
    u = 1e-5 * (1 + 1e-5) / (1 - 1e-5) * integral
    return u, temperature[:, 4] + 20


left, left_T = bar(0)
event = np.flatnonzero(left > 0.0001)[0]
right, probe = bar(event)
for path, (young, nominal) in zip(
    sys.argv[1:], ((2e11, True), (4e11, True), (2e11, False)), strict=True
):
    data = json.loads(Path(path).read_text())
    inputs = data["scientific_inputs"]["record"]
    np.testing.assert_equal(
        inputs["model"]["sha256"],
        sha256(Path(__file__).with_name("case.py").read_bytes()).hexdigest(),
    )
    np.testing.assert_equal(inputs["young"], young)
    np.testing.assert_equal(inputs["alpha"], 1e-5 if nominal else 0.0)
    q = {x["name"]: x["value"] for x in data["quantity_records"]}
    history = {x["name"]: x for x in data["history_records"]}
    np.testing.assert_equal(data["status"], "completed")
    np.testing.assert_equal(data["verification"]["acceptable"], nominal)
    np.testing.assert_equal(q["triggered"], int(nominal))
    if nominal:
        np.testing.assert_equal(q["event"], times[event])
        if not 0 <= q["post_event_error"] <= 5:
            raise ValueError("CEA criterion failed")
    elif "event" in q or "post_event_error" in q:
        raise ValueError("an inactive switch has no timestamp or temperature score")
    for key, values, initial, tol in (
        ("left_tip", left, 0.0, 1e-12),
        ("right_tip", -right, 0.0, 1e-12),
        ("left_T", left_T, left_T, 1e-8),
        ("P9", probe, 20.0, 1e-8),
    ):
        np.testing.assert_array_equal(history[key]["abscissa"], times)
        diff = np.array(history[key]["values"]) - (values if nominal else initial)
        print(path, key, np.max(abs(diff)))
        np.testing.assert_allclose(diff, 0.0, rtol=0, atol=tol, equal_nan=False)
