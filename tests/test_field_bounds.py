# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical admission, independent of relative prediction errors."""

from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pytest

from agentfem import learning


def problem():
    return learning.FieldSignature(
        layout="version-1",
        inputs=(learning.FieldEncoding("load", "input", "N", shape=()),),
        outputs=(learning.FieldEncoding("vm", "output", "Pa", shape=(2,)),),
    )


def contract():
    return replace(problem(), output_bounds={"vm": (0, None)})


def reference(q):
    return {"vm": q["load"][:, None] * np.array([0.0, 1.0])}


def wrong(q):
    values = reference(q)
    values["vm"][:, 0] = -1e-13
    return values


def test_legacy_fingerprint_and_bounded_roundtrip():
    old = problem()
    assert old.summary()["schema"] == "agentfem.field-signature.v1"
    assert (
        old.fingerprint
        == "sha256:2c4356379a792690525815f738c555c3ba8b7b90002246bb62863e73ab383b56"
    )
    bounds = {"vm": [0, None]}
    spec = replace(old, output_bounds=bounds)
    bounds["vm"][0] = -1
    assert spec.fingerprint == contract().fingerprint != old.fingerprint
    with pytest.raises(TypeError):
        spec.output_bounds["vm"] = (-1, None)
    doc = json.loads(json.dumps(spec.summary()))
    assert doc["schema"] == "agentfem.field-signature.v2"
    assert learning.FieldSignature.from_summary(doc).fingerprint == spec.fingerprint
    assert deepcopy(spec).fingerprint == spec.fingerprint
    assert deepcopy(old).fingerprint == old.fingerprint
    with pytest.raises(ValueError, match="Incompatible"):
        old.bind(reference, signature=spec, revision="a")
    for record in (
        {**doc, "schema": old.summary()["schema"]},
        {**doc, "output_bounds": {}},
        {**old.summary(), "output_bounds": {}},
    ):
        with pytest.raises(ValueError, match="canonical"):
            learning.FieldSignature.from_summary(record)


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        {"load": (1, 3)},
        {"vm": (None, None)},
        {"vm": (2, 1)},
        {"vm": (False, 1)},
        {"vm": ("zero", None)},
        {"vm": (0,)},
        {"vm": [np.nan, 1]},
        {"vm": [0, np.inf]},
        {"vm": [0, 2**53 + 1]},
        {"vm": "01"},
        {"vm": {0, 1}},
    ],
)
def test_reject_incoherent_bounds(bounds):
    with pytest.raises(ValueError):
        replace(problem(), output_bounds=bounds)


def test_every_value_including_extreme_and_narrow_types():
    spec = replace(problem(), output_bounds={"vm": (0, 1)})
    x = {"vm": np.array([[0.0, 1.0], [0.0, 1.0]])}
    checked = spec.validate_outputs(x, count=2)
    x["vm"][1, 0] = np.nextafter(1.0, 2.0)
    assert checked["vm"][1, 0] == 0
    with pytest.raises(learning.FieldBoundsError) as info:
        spec.validate_outputs(x, count=2)
    exc = info.value
    assert str(deepcopy(exc)) == str(exc)
    assert (exc.field, exc.case, exc.side) == ("vm", 1, "upper")
    with pytest.raises(ValueError, match="real"):
        spec.validate_outputs({"vm": np.array([[0j, 1j]])}, count=1)
    with pytest.raises(ValueError, match="positive"):
        spec.validate_outputs({"vm": np.empty((0, 2))}, count=0)
    for limit, value, dtype in (
        (1 - 1e-10, 1, np.float32),
        (2**53, 2**53 + 1, np.int64),
    ):
        spec = replace(problem(), output_bounds={"vm": (None, limit)})
        with pytest.raises(learning.FieldBoundsError):
            spec.validate_outputs({"vm": np.array([[value, 0]], dtype=dtype)}, count=1)
    spec = replace(
        problem(),
        outputs=(learning.FieldEncoding("vm", "output", "Pa", shape=()),),
        output_bounds={"vm": (0, 0)},
    )
    with pytest.raises(learning.FieldBoundsError, match="case 1"):
        spec.validate_outputs({"vm": [0, -1]}, count=2)


def test_submission_and_reference_cannot_smuggle_unphysical_outputs():
    spec = contract()
    q = {"load": np.array([1.0, 2.0, 3.0])}
    with pytest.raises(learning.FieldBoundsError, match="lower"):
        spec.bind(wrong, revision="a", signature=spec).submit(q)
    data = spec.bind(reference, revision="b", signature=spec).submit(q)
    spec.bind_submission(data, expected_fingerprint=data.fingerprint)
    altered = replace(data, fields={**q, **wrong(q)})
    with pytest.raises(learning.FieldBoundsError):
        spec.bind_submission(altered, expected_fingerprint=altered.fingerprint)


def test_violation_is_contract_failure_not_permission_to_solve():
    spec = contract()
    budget = learning.SolveBudget(2)
    for inside in (True, False):
        decision = learning.route_fields(
            {"load": [1.0]},
            model=spec.bind(wrong, signature=spec, revision="a"),
            reference=spec.bind(wrong, signature=spec, revision="b"),
            policy_id="fixed",
            domain=lambda q, active=inside: active,
            check=lambda *_: pytest.fail(),
            reference_check=lambda *_: pytest.fail(),
            budget=budget,
        )
        assert decision.status == "failed" and decision.prediction is None
        assert decision.error_type == "FieldBoundsError"
        assert decision.reference_calls == int(not inside)
    assert budget.remaining == 1


def test_validation_reference_and_candidate_both_bound():
    spec = contract()

    def review(author, oracle):
        x = {"load": np.array([1.0, 2.0])}
        return learning.evaluate_fields(
            models={"candidate": spec.bind(author, revision="a", signature=spec)},
            training_ids=["training"],
            validation=(("a", "b"), x, oracle(x)),
            calibration_ids=("c", "d", "e", "f"),
            test_ids=("g", "h"),
            limits={"vm": {"worst_l2": 0.05}},
            objective=("vm", "worst_l2"),
            coverage=0.8,
            load_calibration=lambda _: pytest.fail(),
        )

    with pytest.raises(learning.FieldBoundsError):
        review(reference, wrong)
    report = review(wrong, reference)
    assert report["status"] == "predictor_failed" and not report["accepted"]
    assert report["failure"]["error_type"] == "FieldBoundsError"
    assert report["failure"]["stage"] == "conformance"
