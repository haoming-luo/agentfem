# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest

from agentfem import learning


def test_interval_guard_uses_closed_band_even_for_zero_width():
    clear = learning.threshold_clear
    assert clear([[0.5, 0.7], [1.3, 1.4]], threshold=1.0, guard=0.25) is True
    assert not clear([[0.7, 0.75]], threshold=1.0, guard=0.25)
    assert not clear([[1.25, 1.6]], threshold=1.0, guard=0.25)
    assert not clear([[1.0, 1.0]], threshold=1.0)
    assert not clear([[-1, -1], [-0.1, 1.0]], threshold=0)
    assert clear([[np.nextafter(1.0, 2.0), 2]], threshold=1.0)
    assert clear([[-3, -2], [0, 1]], threshold=-1)
    assert clear(
        np.array([[1.0, 1.0]], dtype=np.float32), threshold=np.nextafter(1.0, 2.0)
    )


def test_mixed_strength_cases_do_not_erase_small_residuals():
    result = learning.sampled_field_errors(
        [[1.0e120], [1.0e-100]], [[1.0e120], [2.0e-100]]
    )
    assert result["all"]["global_l2"] == pytest.approx(1.0e-220, abs=0, rel=1.0e-12)
    assert result["all"]["worst_l2"] == 1.0
    with pytest.raises(ValueError, match="representable"):
        learning.sampled_field_errors([[1.0e200], [1.0e-200]], [[1.0e200], [2.0e-200]])


@pytest.mark.parametrize(
    "bounds",
    [
        [],
        [0, 1],
        [[0, 2, 1]],
        [[1, 0]],
        [[0, float("inf")]],
        [[np.nan, 0]],
        [[True, False]],
        np.ma.array([[1.0, 2.0]], mask=[[False, True]]),
        [["1", "2"]],
        [[0j, 1j]],
    ],
)
def test_invalid_interval_not_an_independent_decision(bounds):
    with pytest.raises(ValueError):
        learning.threshold_clear(bounds, threshold=0.0)


@pytest.mark.parametrize(
    "t,g",
    [
        (np.inf, 0),
        (0, -1.0),
        (1, False),
        (True, 1),
        (0, np.nan),
        (None, 1),
        (1, [1]),
        (1.0e308, 1.0e308),
    ],
)
def test_invalid_guard_policy(t, g):
    with pytest.raises(ValueError):
        learning.threshold_clear([[0, 1]], threshold=t, guard=g)


def test_masked_data_are_not_complete_just_because_underlying_values_are_finite():
    raw = np.ma.array([[1.0, 1.0e6]], mask=[[False, True]])
    with pytest.raises(ValueError, match="[Mm]asked"):
        learning.sampled_field_errors(raw, raw.data)
    with pytest.raises(ValueError, match="[Mm]asked"):
        learning.sampled_field_errors(raw.data, raw.data, regions={"tip": raw > 0})
    with pytest.raises(ValueError, match="[Mm]asked"):
        learning.predict_fields(
            {},
            predict=lambda _: {"y": raw},
            domain=lambda _: True,
            output_shapes={"y": (1, 2)},
        )
    with pytest.raises(ValueError, match="[Mm]asked"):
        learning.calibrate_field_errors(
            lambda _: {"y": raw},
            model_id="test",
            development_ids=["a"],
            calibration=(["b"], None, {"y": raw.data}),
            limits={"y": {"peak_relative": 1.0}},
            coverage=0.5,
        )


def test_missing_row_inside_a_batch_cannot_pass_as_an_exact_solution():
    row = np.ma.array([3.0, 4.0], mask=[True, False])
    for batch in ([row], (row,), [[np.ma.masked, 4.0]]):
        with pytest.raises(ValueError, match="Masked"):
            learning.sampled_field_errors(batch, [[3.0, 4.0]])


def test_field_scores_never_erase_large_integer_differences():
    for dtype in (np.int64, np.uint64):
        y = np.array([[2**53]], dtype=dtype)
        assert learning.sampled_field_errors(y, y + 2)["all"]["peak_absolute"] == 2
        with pytest.raises(ValueError, match="representable"):
            learning.sampled_field_errors(y, y + 1)


def test_grouped_interval_detects_crossing_and_rejects_masked_peak():
    report = learning.calibrate_field_errors(
        lambda _: {"y": [[1.1, 1.0]]},
        model_id="test",
        development_ids=["a"],
        calibration=(["b"], None, {"y": [[1.0, 1.0]]}),
        limits={"y": {"peak_relative": 1.0}},
        coverage=0.5,
    )
    options = dict(
        field="y",
        calibration=report,
        model_id="test",
        expected_calibration=report["calibration_id"],
    )
    x = np.array([[0.8, 0.5], [1.1, 0.5]])
    with pytest.raises(ValueError, match="[Mm]asked"):
        learning.calibrated_peak_interval(np.ma.masked_less(x, 0.6), **options)
    bounds = learning.calibrated_peak_interval(x, **options)
    assert learning.threshold_clear(bounds[:1], threshold=1.0)
    assert not learning.threshold_clear(bounds, threshold=1.0)
    assert not learning.threshold_clear(bounds[:1], threshold=1.0, guard=0.15)


def test_relative_l2_does_not_silently_round_to_zero_for_extreme_scales():
    for scale in (1.0e155, 1.0e-160, 1.0e-210, 1.0):
        y = np.array([[1.0, -2.0], [2.0, 1.0]]) * scale
        p = y * 1.01
        metrics = learning.sampled_field_errors(y, p)["all"]
        for label in ("worst_l2", "global_l2", "peak_relative", "worst_linf"):
            assert metrics[label] == pytest.approx(0.01, rel=1.0e-12)
