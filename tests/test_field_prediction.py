# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import numpy as np
from agentfem import learning


def route(inside, fallback=None):
    return learning.predict_fields(
        3,
        predict=lambda x: {"u": [x]},
        domain=lambda x: inside,
        output_shapes={"u": (1,)},
        fallback=fallback,
    )


@pytest.mark.parametrize("inside", [True, False])
def test_checks_are_observers_and_predictions_own_their_fields(inside):
    scratch = np.ones(3)

    def inspect(request, values):
        with pytest.raises(TypeError):
            values["u"] = np.zeros(3)
        with pytest.raises(ValueError):
            values["u"][0] = np.nan
        with pytest.raises(ValueError):
            values["u"].setflags(write=True)
        values["u"].shape = (3, 1)
        scratch.fill(0)
        return True

    result = learning.predict_fields(
        None,
        predict=lambda _: {"u": scratch},
        fallback=lambda _: {"u": scratch},
        domain=lambda _: inside,
        output_shapes={"u": (3,)},
        check=inspect,
        fallback_check=inspect,
    )
    np.testing.assert_array_equal(result.outputs["u"], np.ones(3))
    assert result.outputs["u"].flags.writeable


def test_explicit_routing():
    assert route(True, lambda _: pytest.fail()).source == "neural_operator"
    assert route(False, lambda x: {"u": [2 * x]}).outputs["u"][0] == 6
    with pytest.raises(learning.OutOfDomainError):
        route(False)
    with pytest.raises(TypeError):
        route("false")


@pytest.mark.parametrize("inside", [True, False])
def test_fallback_has_independent_acceptance_and_no_recursion(inside):
    calls = []
    kwargs = dict(
        source="pod",
        predict=lambda x: {"u": [9]},
        domain=lambda x: inside,
        output_shapes={"u": (1,)},
        check=lambda x, y: False,
        fallback=lambda x: calls.append(x) or {"u": [2]},
    )
    with pytest.raises(ValueError, match="fallback failed"):
        learning.predict_fields(42, **kwargs, fallback_check=lambda x, y: False)
    assert calls == [42]
    with pytest.raises(TypeError, match="boolean"):
        learning.predict_fields(42, **kwargs, fallback_check=lambda x, y: "yes")
    result = learning.predict_fields(
        42, **kwargs, fallback_check=lambda x, y: y["u"][0] == 2
    )
    assert result.diagnostics["fallback_check_passed"] is True
    assert result.diagnostics["prediction_check_passed"] is (False if inside else None)
    assert result.diagnostics["predictor_source"] == "pod"
    assert result.source == "high_fidelity_fallback"
    kwargs["domain"] = lambda x: True
    kwargs["check"] = lambda x, y: True
    direct = learning.predict_fields(
        42, **kwargs, fallback_check=lambda x, y: pytest.fail()
    )
    assert (
        direct.source == "pod" and direct.diagnostics["fallback_check_passed"] is None
    )
    assert len(calls) == 3
    kwargs["source"] = "high_fidelity_fallback"
    with pytest.raises(ValueError, match="distinct"):
        learning.predict_fields(42, **kwargs)


def test_scaled_target_does_not_inherit_reference_checks():
    base = learning.predict_fields(
        None,
        predict=lambda _: {"u": [1.0]},
        domain=lambda _: True,
        output_shapes={"u": (1,)},
        check=lambda _, y: y["u"][0] < 2,
    )
    result = learning.scale_linear_response(
        base, load_ratios=[3], assumption="linear", target_in_domain=True
    )
    assert result.diagnostics["prediction_check_passed"] is None
    assert result.diagnostics["linear_response"]["reference_checks"]["prediction_check_passed"]
    assert base.diagnostics["prediction_check_passed"] is True


def test_proportional_response_preserves_case_axis_and_source():
    base = learning.Prediction(
        {"u": np.ones((2, 3, 2)), "vm": [4.0, 5.0]},
        diagnostics={"training_seal": "abc"},
    )
    kwargs = {
        "load_ratios": [0.5, 2],
        "assumption": "elastic, fixed traction direction",
        "target_in_domain": True,
    }
    with pytest.raises(learning.OutOfDomainError):
        learning.scale_linear_response(base, **{**kwargs, "target_in_domain": False})
    result = learning.scale_linear_response(base, **kwargs)
    np.testing.assert_allclose(result.outputs["u"][:, 0, 0], [0.5, 2])
    np.testing.assert_allclose(result.outputs["vm"], [2.0, 10.0])
    assert result.diagnostics["training_seal"] == "abc"
    assert "linear_response" not in base.diagnostics
    for invalid in (
        result,
        route(False, lambda x: {"u": [2 * x]}),
        learning.Prediction(base.outputs, uncertainty={"u": 1}),
    ):
        with pytest.raises(ValueError, match="original"):
            learning.scale_linear_response(invalid, **kwargs)


@pytest.mark.parametrize("ratios", [[1, 2], [0], [-1], [np.nan], [[1]], [True]])
def test_proportional_response_rejects_invalid_loads(ratios):
    with pytest.raises(ValueError):
        learning.scale_linear_response(
            route(True), load_ratios=ratios, assumption="linear", target_in_domain=True
        )


@pytest.mark.parametrize("bad", [{"x": [0]}, {"u": [float("nan")]}, {"u": [[1]]}])
def test_invalid_fallback(bad):
    with pytest.raises(ValueError):
        route(False, lambda _: bad)


def test_in_domain_physical_failure_is_not_extrapolation():
    options = {
        "predict": lambda _: {"u": [9]},
        "domain": lambda _: True,
        "output_shapes": {"u": (1,)},
        "check": lambda _, y: y["u"][0] < 2,
    }
    with pytest.raises(ValueError, match="independent check"):
        learning.predict_fields(None, **options)
    result = learning.predict_fields(None, **options, fallback=lambda _: {"u": [1]})
    assert result.in_domain and result.source == "high_fidelity_fallback"
    assert result.diagnostics["fallback_trigger"] == "prediction_check_failed"
