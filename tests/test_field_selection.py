# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from agentfem import learning


def select(models, **kwargs):
    options = dict(
        training_ids=["a"],
        validation=(["b"], 1, {"u": [[2, 0]]}),
        held_out=(["c"], 2, {"u": [[4, 0]]}),
        limits={"u": {"worst_l2": 0.2, "peak_absolute": 0.5}},
        objective=("u", "worst_l2"),
    )
    return learning.select_field_model(models, **{**options, **kwargs})


def test_freeze_by_worst_region_before_simulating():
    models = {
        "balanced": lambda q: {"u": [[1.92, 1.92]]},
        "global": lambda q: {"u": [[2.0, 1.90]]},
    }
    options = dict(
        validation=(["b"], 1, {"u": [[2.0, 2.0]]}),
        held_out=["future"],
        validation_only=True,
        regions=lambda q: {"left": [True, False], "right": [False, True]},
        region_limits={r: {"u": {"worst_l2": 0.1}} for r in ("left", "right")},
    )
    assert select(models, **options)["selected"] == "global"
    result = select(models, objective_regions=["left", "right"], **options)
    assert result["selected"] == "balanced"
    assert result["held_out"] is None and not result["held_out_loaded"]
    assert result["validation_only"] and not result["accepted"]
    with pytest.raises(ValueError, match="objective region"):
        select(models, objective_regions=["left", "unknown"], **options)
    with pytest.raises(ValueError, match="validation_only"):
        select(models, load_held_out=lambda ids: pytest.fail(), **options)
    with pytest.raises(ValueError, match="overlap"):
        select(models, training_ids=["future"], **options)


def test_predictor_cannot_relax_limits_during_selection():
    limits = {"u": {"worst_l2": 0.05}}

    def predict(q):
        limits["u"]["worst_l2"] = 1.0
        return {"u": [[q, 0]]}

    report = select({"candidate": predict}, limits=limits)
    assert report["selected"] is None
    assert report["limits"]["u"]["worst_l2"] == 0.05


def test_frozen_selection_checks_full_decision_before_loading_references():
    import json

    calls = []
    models = {"linear": lambda x: {"u": [[2 * x, 0]]}}
    params = dict(held_out=["c"], candidate_ids={"linear": "linear-v1"})
    plan = select(models, **params, validation_only=True)
    saved = json.loads(json.dumps(plan))
    options = dict(
        **params,
        expected_selection=saved["selection_id"],
        load_held_out=lambda ids: calls.append(ids) or (ids, 2, {"u": [[4, 0]]}),
    )
    for change in (
        {"candidate_ids": {"linear": "another"}},
        {"held_out": ["unplanned"]},
        {"training_ids": ["different"]},
        {"objective": ("u", "peak_absolute")},
        {"limits": {"u": {"worst_l2": 0.3}}},
        {"validation": (["b"], 3, {"u": [[6, 0]]})},
    ):
        with pytest.raises(ValueError, match="Frozen selection mismatch"):
            select(models, **{**options, **change})
    with pytest.raises(ValueError, match="stable identity"):
        select(models, candidate_ids={})
    with pytest.raises(ValueError, match="deferred loader"):
        select(models, expected_selection=saved["selection_id"])
    assert not calls
    final = select(models, **options)
    assert final["accepted"] and calls == [("c",)]
    assert final["selection_id"] == saved["selection_id"]


def test_frozen_selection_rejects_mutated_validation_and_opaque_inputs():
    import numpy as np

    def predict(x):
        x[:] = 0
        return {"u": [[2, 0]]}

    for value, error in ((np.ones(2), "changed"), (object(), "fingerprintable")):
        with pytest.raises(ValueError, match=error):
            select(
                {"test": predict},
                candidate_ids={"test": "model-v1"},
                validation=(["b"], value, {"u": [[2, 0]]}),
            )


def test_confirmation_has_separate_input_identity_and_detects_mutation():
    params = dict(candidate_ids={"model": "v1"})
    models = {"model": lambda x: {"u": [[2 * x, 0]]}}
    original = select(models, **params)
    revised = select(models, **params, held_out=(["c"], 3, {"u": [[6, 0]]}))
    assert original["held_out"] == revised["held_out"]
    assert original["selection_id"] == revised["selection_id"]
    assert original["held_out_id"] != revised["held_out_id"]
    with pytest.raises(ValueError, match="fingerprintable held_out"):
        select(models, **params, held_out=(["c"], object(), {"u": [[4, 0]]}))

    def mutate(x):
        if isinstance(x, list):
            x.clear()
            return {"u": [[4, 0]]}
        return {"u": [[2, 0]]}

    with pytest.raises(ValueError, match="Held-out data changed"):
        select({"model": mutate}, **params, held_out=(["c"], [2], {"u": [[4, 0]]}))


def test_winner_does_not_change_after_failed_test():
    calls = []

    def second(x):
        calls.append(x)
        return {"u": [[1.9 * x, 0]]}

    result = select({"best": lambda x: {"u": [[2, 0]]}, "second": second})
    assert calls == [1]
    assert result["selected"] == "best" and not result["accepted"]
    assert result["held_out"]["metrics"]["u"]["worst_l2"] == 0.5


def test_selection_abstains_and_rejects_leakage():
    assert select({"bad": lambda x: {"u": [[0, 0]]}})["selected"] is None
    with pytest.raises(ValueError, match="overlap"):
        select({"bad": None}, training_ids=["c"])
    with pytest.raises(ValueError, match="fallback"):
        select(
            {
                "bad": lambda x: learning.Prediction(
                    {"u": [[2, 0]]}, source="high_fidelity_fallback"
                )
            }
        )


def test_deferred_field_labels_require_a_winner_and_exact_group_order():
    seen = []

    def load(ids):
        seen.append(ids)
        return (ids, 2, {"u": [[4, 0], [4, 0]]})

    options = dict(held_out=["c", "d"], load_held_out=load)
    failed = select({"bad": lambda x: {"u": [[0, 0]]}}, **options)
    assert not seen and not failed["held_out_loaded"]
    models = {"ok": lambda x: {"u": [[2 * x, 0]] * x}}
    report = select(models, **options)
    assert report["accepted"] and report["held_out_loaded"] and seen == [("c", "d")]
    with pytest.raises(ValueError, match="order"):
        select(models, held_out=["c", "d"], load_held_out=lambda ids: load(ids[::-1]))
    with pytest.raises(ValueError, match="overlap"):
        select(models, held_out=["b"], load_held_out=load)
    with pytest.raises(ValueError, match="group counts"):
        select(models, held_out=["c"], load_held_out=load)


def test_peak_and_field_objectives_choose_different_models():
    models = {
        "peak": lambda x: {"u": [[2 * x, 0.3 * x]]},
        "field": lambda x: {"u": [[1.9 * x, 0]]},
    }
    assert select(models)["selected"] == "field"
    report = select(models, objective=("u", "peak_absolute"))
    assert report["selected"] == "peak" and report["accepted"]


def test_displaced_hotspot_cannot_hide_behind_equal_peaks():
    report = learning.sampled_field_errors(
        [[100, 0, 80], [0, 100, 80]],
        [[0, 100, 80], [100, 0, 80]],
        regions={
            "hot": [[True, False, False], [False, True, False]],
            "far": [False, False, True],
        },
    )
    assert report["all"]["peak_relative"] == 0
    assert report["all"]["worst_linf"] == 1
    assert report["hot"]["worst_l2"] == 1
    assert report["far"]["worst_l2"] == 0
    failed = select(
        {"moved": lambda _: {"u": [[0, 2]]}},
        limits={"u": {"peak_relative": 0, "worst_linf": 0.2}},
        objective=("u", "peak_relative"),
    )
    assert failed["selected"] is None


def test_region_gate_excludes_global_winner_and_blocks_reselection():
    calls = []

    def masks(request):
        calls.append(request)
        return {"rim": [True, False]}

    # Global winner misses the small first component. The other candidate
    # fails the local gate only on the held-out case.
    models = {
        "global": lambda x: {"u": [[0, 100]]},
        "local": lambda x: {"u": [[1 if x == 1 else 0, 98]]},
    }
    options = {
        "validation": (["v"], 1, {"u": [[1, 100]]}),
        "held_out": (["t"], 2, {"u": [[1, 100]]}),
        "limits": {"u": {"worst_l2": 0.05}},
    }
    assert select(models, **options)["selected"] == "global"
    report = select(
        models,
        regions=masks,
        region_limits={"rim": {"u": {"worst_l2": 0.1}}},
        **options,
    )
    assert calls == [1, 2]
    assert report["selected"] == "local" and not report["accepted"]
    assert report["held_out"]["regions"]["rim"]["u"]["worst_l2"] == 1
    assert not report["validation"]["global"]["passed"]


def test_region_gate_abstention_leaves_holdout_sealed():
    settings = dict(
        regions=lambda x: {"rim": [True, False]},
        region_limits={"rim": {"u": {"peak_relative": 0.01}}},
        held_out=["t"],
        load_held_out=lambda _: pytest.fail("unexpected access"),
    )
    models = {"miss": lambda x: {"u": [[1.9, 0]]}}
    report = select(models, **settings)
    assert not report["held_out_loaded"] and report["selected"] is None
    for change in (
        {"regions": None},
        {"regions": lambda _: {"other": [True, False]}},
        {"regions": lambda _: {"rim": [False, False]}},
        {"region_limits": {"rim": {"s": {"global_l2": 1}}}},
        {"region_limits": {"rim": {"u": {"global_l2": float("nan")}}}},
    ):
        with pytest.raises(ValueError):
            select(models, **{**settings, **change})


def test_conformal_bounds_are_grouped_and_use_finite_sample_rank():
    calls = []

    def predict(rows):
        calls.append(len(rows))
        return {"u": rows}

    def load(ids):
        assert calls == [5]
        return ids, [[9, 10], [13, 10]], {"u": [[10, 10]] * 2}

    report = learning.calibrate_field_errors(
        predict,
        model_id="fixed",
        development_ids=["d"],
        coverage=0.6,
        calibration=(
            ["a", "b", "a", "c", "e"],
            [[10, 10], [11, 10], [15, 10], [10, 10], [12, 10]],
            {"u": [[10, 10]] * 5},
        ),
        limits={"u": {"worst_l2": 1}},
        regions=lambda x: {"rim": [True, False]},
        region_limits={"rim": {"u": {"worst_linf": 0.25}}},
        held_out=["f", "g"],
        load_held_out=load,
    )
    assert calls == [5, 2]
    assert report["group_count"] == 4
    assert report["rank"] == 3
    assert report["bound"] == pytest.approx(0.8)
    assert report["calibration_scores"]["a"] == 2
    assert report["calibration_drivers"]["a"]["case_index"] == 2
    assert report["calibration_drivers"]["a"]["region"] == "rim"
    assert report["held_out"]["drivers"]["g"]["metric"] == "worst_linf"
    assert report["within_limits"]
    assert report["held_out"]["observed_coverage"] == 0.5
    assert report["held_out"]["outside_bound"] == ["g"]
    assert report["held_out"]["outside_limits"] == ["g"]


def test_tolerance_bound_requires_independent_groups_and_uses_exact_rank():
    import math

    def run(n, confidence, *, ids=None):
        return learning.calibrate_field_errors(
            lambda x: {"u": x},
            model_id="frozen",
            development_ids=["fit"],
            coverage=0.90,
            confidence=confidence,
            calibration=(
                ids or [str(i) for i in range(n)],
                [[i + 1] for i in range(n)],
                {"u": [[1]] * n},
            ),
            limits={"u": {"worst_l2": 100}},
        )

    assert run(59, None)["rank"] == 54
    result = run(59, 1 - 0.05 / 3)
    assert result["rank"] == 58 and result["bound"] == pytest.approx(0.57)
    assert result["method"] == "iid_tolerance_group_max_ratio"
    expected = math.comb(59, 58) * 0.9**58 * 0.1 + 0.9**59
    assert result["failure_probability_upper"] == pytest.approx(expected)
    assert run(59, 0.1)["rank"] == 54
    assert run(29, 0.95)["rank"] == 29
    with pytest.raises(ValueError, match="Insufficient"):
        run(56, 0.95, ids=[str(i // 2) for i in range(56)])
    for invalid in (0, 1, True, -0.2, float("nan"), "0.95"):
        with pytest.raises(ValueError, match="confidence"):
            run(59, invalid)


def test_calibration_keeps_frozen_limits_and_does_not_clip_a_failed_bound():
    limits = {"u": {"worst_l2": 0.10}}

    def load(ids):
        limits["u"]["worst_l2"] = 1.0
        return ids, None, {"u": [[10]]}

    report = learning.calibrate_field_errors(
        lambda x: {"u": [[12]]},
        model_id="frozen",
        development_ids=["dev"],
        calibration=(["a"], None, {"u": [[10]]}),
        coverage=0.5,
        limits=limits,
        held_out=["t"],
        load_held_out=load,
    )
    assert report["bound"] == 2 and not report["within_limits"]
    assert report["limits"]["u"]["worst_l2"] == 0.10
    assert report["held_out"]["observed_coverage"] == 1
    assert report["held_out"]["outside_limits"] == ["t"]


def test_bound_identity_precedes_label_access_and_separates_confirmation():
    import json

    calls = []
    options = dict(
        predict=lambda x: {"u": [[1, 1]]},
        model_id="frozen",
        development_ids=["train"],
        calibration=(["a"], [4], {"u": [[1, 1]]}),
        limits={"u": {"worst_l2": 0.1}},
        regions=lambda _: {"rim": [True, False]},
        region_limits={"rim": {"u": {"worst_l2": 0.1}}},
        coverage=0.5,
    )
    plan = json.loads(json.dumps(learning.calibrate_field_errors(**options)))
    options.update(
        held_out=["future"],
        load_held_out=lambda ids: calls.append(ids) or (ids, [9], {"u": [[1, 1]]}),
        expected_calibration=plan["calibration_id"],
    )
    for change in (
        {"model_id": "new"},
        {"calibration": (["a"], [5], {"u": [[1, 1]]})},
        {"regions": lambda _: {"rim": [False, True]}},
        {"limits": {"u": {"worst_l2": 0.2}}},
    ):
        with pytest.raises(ValueError, match="Frozen calibration mismatch"):
            learning.calibrate_field_errors(**{**options, **change})
    assert not calls
    final = learning.calibrate_field_errors(**options)
    assert calls == [("future",)]
    assert {**final, "held_out": None} == plan
    assert final["held_out"]["input_id"] != plan["calibration_input_id"]


def test_field_callbacks_cannot_move_probes_during_audit():
    def mask(request):
        request[0] = 2
        return {"rim": [True, False]}

    options = dict(
        regions=mask,
        region_limits={"rim": {"u": {"worst_l2": 0.1}}},
    )
    with pytest.raises(ValueError, match="changed"):
        select(
            {"model": lambda _: {"u": [[1, 1]]}},
            validation=(["b"], [1], {"u": [[1, 1]]}),
            candidate_ids={"model": "frozen"},
            **options,
        )
    with pytest.raises(ValueError, match="changed"):
        learning.calibrate_field_errors(
            lambda _: {"u": [[1, 1]]},
            model_id="frozen",
            development_ids=["dev"],
            calibration=(["a"], [1], {"u": [[1, 1]]}),
            limits={"u": {"worst_l2": 0.1}},
            coverage=0.5,
            **options,
        )
    with pytest.raises(ValueError, match="trimmed"):
        select({"model": lambda _: {"u": [[1, 1]]}}, training_ids=["b "])


def test_calibration_refuses_overlap_underpowered_and_invalid_fields():
    options = dict(
        model_id="fixed",
        development_ids=["train"],
        coverage=0.5,
        calibration=(["a", "a"], None, {"u": [[1], [1]]}),
        limits={"u": {"worst_l2": 0.1}},
    )
    for updates in (
        {"coverage": 0.99},
        {"development_ids": ["a "]},
        {"development_ids": ["a"]},
        {"held_out": ["a"], "load_held_out": lambda ids: None},
        {"limits": {"u": {"worst_l2": 0}}},
    ):
        with pytest.raises(ValueError):
            learning.calibrate_field_errors(
                lambda x: pytest.fail("not called"), **{**options, **updates}
            )
    with pytest.raises(ValueError, match="fallback"):
        learning.calibrate_field_errors(
            lambda x: learning.Prediction(
                {"u": [[1], [1]]}, source="high_fidelity_fallback"
            ),
            **options,
        )
    with pytest.raises(ValueError, match="order"):
        learning.calibrate_field_errors(
            lambda x: {"u": [[1], [1]]},
            held_out=["b"],
            load_held_out=lambda ids: (["a"], None, {"u": [[1]]}),
            **options,
        )


def test_calibrated_peak_interval_inverts_reference_denominator_and_checks_coverage():
    import numpy as np
    from copy import deepcopy

    masks = {"left": [True, False], "right": [False, True]}
    report = learning.calibrate_field_errors(
        lambda x: {"vm": [[9.0, 10.0]]},
        model_id="fixed",
        development_ids=["a"],
        calibration=(["b"], None, {"vm": [[10.0, 10.0]]}),
        limits={"vm": {"worst_l2": 0.2}},
        regions=lambda _: masks,
        region_limits={
            "left": {"vm": {"worst_linf": 0.2}},
            "right": {"vm": {"peak_relative": 0.3}},
        },
        coverage=0.5,
        held_out=["c"],
        load_held_out=lambda ids: (ids, None, {"vm": [[10.0, 10.0]]}),
    )
    options = dict(
        calibration=report,
        model_id="fixed",
        expected_calibration=report["calibration_id"],
        field="vm",
        regions=masks,
    )
    values = [[[-100, 25]], [[10, 50]]]
    np.testing.assert_allclose(
        learning.calibrated_peak_interval(values, **options),
        [[100 / 1.15, 100 / 0.85], [50 / 1.15, 50 / 0.85]],
    )
    altered = deepcopy(report)
    altered["bound"] = 0
    for update in (
        {"calibration": altered},
        {"model_id": "wrong"},
        {"expected_calibration": "wrong"},
        {"regions": None},
        {"regions": {**masks, "left": masks["right"]}},
        {"regions": {**masks, "left": [True, True, True]}},
        {"regions": {**masks, "left": [False, False]}},
    ):
        with pytest.raises(ValueError):
            learning.calibrated_peak_interval(values, **{**options, **update})


@pytest.mark.parametrize("error", [0.0, 0.5, 1.0, 1.25])
def test_global_calibrated_peak_bounds(error):
    report = learning.calibrate_field_errors(
        lambda _: {"u": [[1.0 + error]]},
        model_id="frozen",
        development_ids=["a"],
        calibration=(["b"], None, {"u": [[1.0]]}),
        coverage=0.5,
        limits={"u": {"peak_relative": 1.0}},
    )
    options = dict(
        calibration=report,
        model_id="frozen",
        field="u",
        expected_calibration=report["calibration_id"],
    )
    if error >= 1:
        with pytest.raises(ValueError):
            learning.calibrated_peak_interval([[1.0]], **options)
    else:
        assert learning.calibrated_peak_interval([[1.0]], **options).tolist() == [
            [1 / (1 + error), 1 / (1 - error)]
        ]


def test_region_excludes_all_components_of_a_probe():
    scores = learning.sampled_field_errors(
        [[[3, 0], [4, 1]]], [[[3, 100], [0, 100]]], regions={"tip": [True, False]}
    )
    assert scores["tip"]["worst_l2"] == pytest.approx(0.8)
    for bad in ([1, 0], [False, False], [True], [False, True]):
        with pytest.raises(ValueError):
            learning.sampled_field_errors([[1, 0]], [[1, 1]], regions={"tip": bad})


@pytest.mark.parametrize("vector", [False, True])
def test_registered_field_errors_require_both_probe_sets(vector):
    y = np.arange(1.0, 13.0).reshape(2, 2, 3)
    if not vector:
        y = y[:, 0]
    x = np.array([[0.0], [0.25], [0.5]])
    for points in (x, np.hstack([x, x]), np.stack([x, x + 1])):
        expected = learning.sampled_field_errors(
            y, y * 1.1, regions={"tip": [False, True, False]}
        )
        assert (
            learning.sampled_field_errors(
                y,
                y * 1.1,
                regions={"tip": [False, True, False]},
                reference_points=points,
                predicted_points=points.copy(),
            )
            == expected
        )
        for changed in (
            None,
            points[..., ::-1, :],
            points.astype(np.float32),
            np.nextafter(points, np.inf),
            points[..., 1:, :],
        ):
            with pytest.raises(ValueError, match="probe coordinates"):
                learning.sampled_field_errors(
                    y, y, reference_points=points, predicted_points=changed
                )
    with pytest.raises(ValueError, match="probe coordinates"):
        learning.sampled_field_errors(y, y, predicted_points=x)


def test_registered_probes_reject_ambiguous_cases_and_multivalued_coordinates():
    q = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    response = np.ones((2, 3))
    bad = [
        np.stack([q, q, q]),
        np.empty((3, 0)),
        q.ravel(),
        np.zeros((3, 4)),
        q.astype(bool),
        q.astype(complex),
        q.astype(object),
        q * np.nan,
        np.full_like(q, np.inf),
        np.stack([q, q[[0, 0, 2]]]),
        q[[0, 1, 0]],
    ]
    for points in bad:
        with pytest.raises(ValueError, match="probe coordinates"):
            learning.sampled_field_errors(
                response, response, reference_points=points, predicted_points=points
            )
    cases = np.stack([q, q + 1])
    with pytest.raises(ValueError, match="probe coordinates"):
        learning.sampled_field_errors(
            response, response, reference_points=cases, predicted_points=cases[::-1]
        )
