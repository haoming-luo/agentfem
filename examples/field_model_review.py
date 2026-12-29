# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate two NumPy models for steady heat flow, then route three requests.

Unit length, conductivity k(x) = 10 (1 + a x) W/(m K), T(0)=0 K rise
and k T' = 100 W/m². The reference is analytical, not a numerical solve.
"""

import json

import numpy as np

from agentfem import learning

X = np.linspace(0, 1, 65)
problem = learning.FieldSignature(
    layout="unit-rod:65-equispaced-increasing-x",
    inputs=(learning.FieldEncoding("a", "input", "1", shape=()),),
    outputs=(
        learning.FieldEncoding(
            "rise", "output", "K", shape=X.shape, representation="point_samples"
        ),
    ),
)


def exact(q):
    a = q["a"][:, None]
    return {"rise": 10 * np.log1p(a * X) / a}


def series(q):
    z = q["a"][:, None] * X
    return {"rise": 10 * X * (1 - z / 2 + z**2 / 3)}


def samples(ids):
    q = {"a": np.array(ids, dtype=float) / 100}
    return ids, q, exact(q)


def review():
    candidates = {
        "linear": problem.bind(
            lambda q: {"rise": np.tile(10 * X, (len(q["a"]), 1))},
            revision="constant-k-v1",
            signature=problem,
        ),
        "series": problem.bind(series, revision="quadratic-v1", signature=problem),
    }
    protocol = dict(
        models=candidates,
        training_ids=("1", "2"),  # reserved for development, no fitting here
        validation=samples(("9", "29")),
        calibration_ids=("6", "10", "14", "18", "22", "26", "30", "34", "38"),
        test_ids=("7", "16", "25", "33"),
        limits={"rise": {"worst_l2": 0.02, "peak_relative": 0.02}},
        objective=("rise", "worst_l2"),
        coverage=0.9,
        load_calibration=samples,
    )
    frozen = learning.evaluate_fields(**protocol)
    if frozen["status"] != "frozen":
        raise RuntimeError(frozen["status"])
    # In a real evaluation the reviewer retains the plan ID and test labels.
    report = learning.evaluate_fields(
        **protocol, expected_plan=frozen["plan_id"], load_test=samples
    )
    if not report["accepted"]:
        raise RuntimeError(report["status"])
    model = candidates[report["selection"]["selected"]]
    reference = problem.bind(exact, revision="analytical-v1", signature=problem)
    budget = learning.SolveBudget(1)

    def physical(q, y):
        t = y["rise"][0]
        return t[0] == 0 and np.all(np.diff(t) > 0)

    decisions = [
        learning.route_fields(
            {"a": np.array([a])},
            model=model,
            policy_id="rod:monotone:0.05-to-0.38:v1",
            domain=lambda q: 0.05 <= q["a"][0] <= 0.38,
            check=physical,
            reference=reference,
            reference_check=physical,
            budget=budget,
        ).summary()
        for a in (0.2, 0.5, 0.6)
    ]
    return {"evaluation": report, "decisions": decisions}


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
