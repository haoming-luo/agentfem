# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent, one-dimensional check of both bars without AgentFEM."""

import json
import math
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


def bar(start, alpha):
    temperature = np.zeros((len(times), 21))
    for n in range(start, len(times) - 1):
        a = m + (times[n + 1] - times[n]) * k
        rhs = (m @ temperature[n]) - 480 * a[:, 0]
        temperature[n + 1, 0] = 480
        temperature[n + 1, 1:-1] = np.linalg.solve(a[1:-1, 1:-1], rhs[1:-1])
    # sigma_xx=0; eps_yy=eps_zz=0. Integrate the chordal thermal strain.
    integral = h * (temperature[:, 2:-1:2].sum(axis=1) + temperature[:, 0] / 2)
    u = alpha * (1 + 1e-5) / (1 - 1e-5) * integral
    return u, temperature[:, 4] + 20


def check(path, young, alpha, clearance):
    data = json.loads(Path(path).read_text())
    inputs = data["scientific_inputs"]["record"]
    np.testing.assert_equal(
        inputs["model"]["sha256"],
        sha256(Path(__file__).with_name("case.py").read_bytes()).hexdigest(),
    )
    gap = 0.0002
    for name, expected in (("young", young), ("alpha", alpha), ("gap", gap),
                           ("switch_clearance", clearance)):
        np.testing.assert_equal(inputs[name], expected)

    # Use the integrated left strain, never the reported event or P9, to
    # determine the first strict crossing and start the next heating interval.
    left, left_T = bar(0, alpha)
    crossed = left > gap - clearance
    first = next((n for n, hit in enumerate(crossed) if hit), None)
    right, probe = bar(first if first is not None else len(times), alpha)
    active = first is not None and first + 1 < len(times)

    q = {x["name"]: x["value"] for x in data["quantity_records"]}
    history = {x["name"]: x for x in data["history_records"]}
    np.testing.assert_equal(data["status"], "completed")
    np.testing.assert_equal(data["verification"]["acceptable"], active)
    np.testing.assert_equal(q["triggered"], int(active))
    observed_crossings = np.asarray(history["left_tip"]["values"]) > gap - clearance
    np.testing.assert_array_equal(observed_crossings, crossed)
    if active:
        np.testing.assert_equal(q["event"], times[first])
        print(path, "first crossing (s)", times[first])
        # Rebuild the deck score from P9 using only the independently timed interval.
        errors = []
        for n in range(first + 1, len(times)):
            scale = 2 * math.sqrt(14.6 / (7800 * 460) * (times[n] - times[first]))
            ref = 500 - 480 * math.erf(0.0198 / scale) / math.erf(0.1 / scale)
            errors.append(abs(history["P9"]["values"][n] - ref) / ref)
        score = 100 * math.fsum(errors) / len(errors)
        np.testing.assert_allclose(q["post_event_error"], score, rtol=0, atol=1e-11)
        if not 0 <= q["post_event_error"] <= 5:
            raise ValueError("CEA criterion failed")
    elif "event" in q or "post_event_error" in q:
        raise ValueError("an inactive switch has no timestamp or temperature score")
    claims = data["verification"]["claims"]
    expected_claims = [("closure", q["triggered"], 1, 0, "passed" if active else "failed")]
    if active:
        expected_claims.append(("post_event", q["post_event_error"], 0, 5, "passed"))
    np.testing.assert_equal(
        [(c["name"], c["actual"], c["expected"], c["absolute_tolerance"], c["status"]) for c in claims],
        expected_claims,
    )
    for key, expected, tol in (
        ("left_tip", left, 1e-12),
        ("right_tip", -right, 1e-12),
        ("left_T", left_T, 1e-8),
        ("P9", probe, 1e-8),
    ):
        np.testing.assert_array_equal(history[key]["abscissa"], times)
        values = np.asarray(history[key]["values"])
        np.testing.assert_equal(values.shape, times.shape)
        np.testing.assert_allclose(values, expected, rtol=0, atol=tol, equal_nan=False)
        print(path, key, np.max(abs(values - expected)))


if len(sys.argv) not in (4, 5):
    raise SystemExit("usage: check.py BASE STIFF NEGATIVE_ALPHA [EARLIER]")
check(sys.argv[1], 2e11, 1e-5, 0.0001)
check(sys.argv[2], 4e11, 1e-5, 0.0001)
check(sys.argv[3], 2e11, 0.0, 0.0001)
if len(sys.argv) == 5:
    check(sys.argv[4], 2e11, 1e-5, 0.000101)
