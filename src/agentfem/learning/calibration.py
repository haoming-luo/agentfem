# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Split-conformal joint error bounds for one frozen sampled-field predictor."""

from collections.abc import Mapping
from math import ceil
from numbers import Real

import numpy as np

from ..provenance import content_fingerprint
from ..surrogates import Prediction
from .prediction import _dense, _review_values
from .selection import _metrics, _snapshot, _split_identity, _validate_limits


def _group_ids(values):
    if isinstance(values, str):
        raise ValueError("Expected a sequence of geometry or specimen IDs.")
    values = tuple(values)
    if not values or not all(
        isinstance(key, str) and key and key == key.strip() for key in values
    ):
        raise ValueError("Expected nonempty, trimmed group IDs.")
    return values


def _score_groups(predict, split, ids, limits, regions, region_limits):
    _, request, reference = split
    if not isinstance(reference, Mapping) or set(reference) != set(limits):
        raise ValueError("Reference fields must match limits.")
    before = _split_identity("scoring", split, {})
    output = predict(request)
    if isinstance(output, Prediction):
        if not output.in_domain or output.source == "high_fidelity_fallback":
            raise ValueError(
                "Cannot calibrate on fallback or out-of-domain predictions."
            )
        output = output.outputs
    if not isinstance(output, Mapping) or set(output) != set(limits):
        raise ValueError("Prediction must match limits.")
    masks = {} if regions is None else regions(request)
    if not isinstance(masks, Mapping) or set(masks) != set(region_limits):
        raise ValueError("Region masks must match regional limits.")
    masks = {key: _dense(mask) for key, mask in masks.items()}
    if any(m.ndim != 1 and (m.ndim != 2 or len(m) != len(ids)) for m in masks.values()):
        raise ValueError("Regional masks must be per probe or per case and probe.")
    y = {key: _dense(v) for key, v in reference.items()}
    p = {key: _dense(v) for key, v in output.items()}
    if any(
        y[k].ndim < 2 or y[k].shape != p[k].shape or len(y[k]) != len(ids) for k in y
    ):
        raise ValueError("Group IDs, references and predicted field shapes must match.")

    def ratios(region, scores, bounds):
        for field, metrics in bounds.items():
            for metric, limit in metrics.items():
                error = scores[field][metric]
                yield {
                    "region": region,
                    "field": field,
                    "metric": metric,
                    "error": error,
                    "limit": limit,
                    "ratio": error / limit,
                }

    groups = {}
    drivers = {}
    for i, key in enumerate(ids):
        sample = slice(i, i + 1)
        scores, local = _metrics(
            {k: v[sample] for k, v in y.items()},
            {k: v[sample] for k, v in p.items()},
            {k: v if v.ndim == 1 else v[sample] for k, v in masks.items()},
            region_limits,
        )
        checks = list(ratios("all", scores, limits))
        for region, bounds in region_limits.items():
            checks.extend(ratios(region, local[region], bounds))
        driver = max(checks, key=lambda item: item["ratio"])
        value = float(driver["ratio"])
        if not np.isfinite(value):
            raise ValueError("Non-finite normalized error.")
        if key not in groups or value > groups[key]:
            groups[key] = value
            drivers[key] = {**driver, "case_index": i}
    if before != _split_identity("scoring", split, {}):
        raise ValueError("Scientific inputs changed during field calibration.")
    evidence = content_fingerprint(
        {"ids": ids, "split": _split_identity("scoring", split, masks)}
    )
    return groups, drivers, evidence


def _calibration_plan(ids, limits, coverage, confidence, regions, region_limits):
    """Check feasibility without loading references or executing a predictor."""
    if (regions is not None) != bool(region_limits):
        raise ValueError("Supply region masks and regional limits together.")
    if regions is not None and not callable(regions):
        raise TypeError("Expected a callable regions(request).")
    return _criteria(ids, limits, coverage, confidence, region_limits)


def _criteria(ids, limits, coverage, confidence, region_limits):
    """Shared arithmetic for prospective planning and offline release review."""
    if not isinstance(coverage, Real) or not 0 < coverage < 1:
        raise ValueError("Require coverage strictly between zero and one.")
    if confidence is not None and (
        not isinstance(confidence, Real) or not 0 < confidence < 1
    ):
        raise ValueError("Require confidence strictly between zero and one.")
    region_limits = {} if region_limits is None else region_limits
    if not isinstance(region_limits, Mapping):
        raise ValueError("Supply region masks and regional limits together.")
    if not all(isinstance(k, str) and k.strip() and k != "all" for k in region_limits):
        raise ValueError("Expected named regions other than 'all'.")
    for bounds in (limits, *region_limits.values()):
        _validate_limits(bounds)
        if not set(bounds) <= set(limits) or any(
            v <= 0 for metrics in bounds.values() for v in metrics.values()
        ):
            raise ValueError("Calibration requires positive limits on declared fields.")

    # Detach approval criteria before calling a predictor or an external loader.
    limits = _snapshot(limits)
    region_limits = {k: _snapshot(v) for k, v in region_limits.items()}
    n = len(set(ids))
    rank = ceil((n + 1) * float(coverage))
    tolerance = {}
    if confidence is not None:
        from scipy.stats import binom

        # For iid scores, a rank-r upper limit misses the target quantile
        # only if at least r scores fall strictly below that quantile.
        # Use the survival function directly to resolve small tail risks.
        risk = 1.0 - float(confidence)
        low, high = rank, n + 1
        while low < high:
            mid = (low + high) // 2
            if binom.sf(mid - 1, n, float(coverage)) <= risk:
                high = mid
            else:
                low = mid + 1
        rank = low
        if rank <= n:
            tolerance = {
                "confidence": float(confidence),
                "failure_probability_upper": float(
                    binom.sf(rank - 1, n, float(coverage))
                ),
            }
    if rank > n:
        raise ValueError(
            "Insufficient independent calibration groups for finite bound."
        )
    return limits, region_limits, n, rank, tolerance


def calibrate_field_errors(
    predict,
    *,
    model_id,
    development_ids,
    calibration,
    limits,
    coverage,
    confidence=None,
    regions=None,
    region_limits=None,
    held_out=None,
    load_held_out=None,
    expected_calibration=None,
):
    """Bound the largest error/limit ratio for an exchangeable future group.

    Freeze the predictor and all limits before collecting calibration data.
    Use (group IDs, request, reference fields) as in select_field_model.
    Include all groups used in fitting, selection or tuning in development_ids.
    Repeated group IDs contribute one maximum, not independent observations.
    Pass optional held_out IDs and a loader to measure prospective coverage.
    Pass the first report's calibration_id as expected_calibration to
    require the same decision before opening the prospective split.
    This is a marginal bound, not a guarantee for a particular geometry.
    Optional confidence requests a one-sided nonparametric tolerance bound
    for independent, identically distributed groups. The order statistic
    then meets both the marginal rank and the binomial confidence condition.
    """
    if not isinstance(model_id, str) or not model_id.strip() or not callable(predict):
        raise ValueError("A frozen predictor and its identity are required.")
    development = _group_ids(development_ids)
    ids = _group_ids(calibration[0])
    if (held_out is None) != (load_held_out is None) or (
        load_held_out is not None and not callable(load_held_out)
    ):
        raise ValueError("Provide both held_out IDs and a callable loader.")
    test = () if held_out is None else _group_ids(held_out)
    if set(development).intersection(ids) or set(test).intersection(
        (*development, *ids)
    ):
        raise ValueError(
            "Group overlap between development, calibration or held-out data."
        )
    limits, region_limits, n, rank, tolerance = _calibration_plan(
        ids, limits, coverage, confidence, regions, region_limits
    )
    scores, drivers, identity = _score_groups(
        predict, calibration, ids, limits, regions, region_limits
    )
    bound = sorted(scores.values())[rank - 1]
    report = {
        "method": (
            "split_conformal_group_max_ratio"
            if confidence is None
            else "iid_tolerance_group_max_ratio"
        ),
        **tolerance,
        "model_id": model_id,
        "coverage": float(coverage),
        "group_count": n,
        "rank": rank,
        "bound": bound,
        "within_limits": bound <= 1,
        "limits": limits,
        "region_limits": region_limits,
        "development_ids": sorted(set(development)),
        "calibration_input_id": identity,
        "calibration_scores": scores,
        "calibration_drivers": drivers,
        "held_out": None,
    }
    report["calibration_id"] = content_fingerprint(report)
    if (
        expected_calibration is not None
        and expected_calibration != report["calibration_id"]
    ):
        raise ValueError("Frozen calibration mismatch; held-out data not loaded.")
    if test:
        observed = load_held_out(test)
        if _group_ids(observed[0]) != test:
            raise ValueError("Held-out group order differs from the plan.")
        actual, drivers, prospective_id = _score_groups(
            predict, observed, test, limits, regions, region_limits
        )
        report["held_out"] = {
            "input_id": prospective_id,
            "scores": actual,
            "drivers": drivers,
            "observed_coverage": sum(v <= bound for v in actual.values()) / len(actual),
            "outside_bound": [k for k, v in actual.items() if v > bound],
            "outside_limits": [k for k, v in actual.items() if v > 1],
        }
    return report


def calibrated_peak_interval(
    values, *, field, calibration, model_id, expected_calibration, regions=None
):
    """Invert a calibrated relative error on absolute component peaks.

    Return one (lower, upper) pair per case. Supply the same physical
    sampling convention and regional masks used during calibration.
    These are statistical screening intervals, not design allowables.
    """
    if not isinstance(calibration, Mapping):
        raise TypeError("Provide a calibration report.")
    frozen = dict(calibration)
    frozen["held_out"] = None
    seal = frozen.pop("calibration_id", None)
    if (
        not isinstance(expected_calibration, str)
        or seal != expected_calibration
        or seal != content_fingerprint(frozen)
        or model_id != frozen["model_id"]
    ):
        raise ValueError("Calibration or model identity mismatch.")
    if not frozen["within_limits"]:
        raise ValueError("Calibration exceeds the requested limits.")
    array = _dense(values)
    if (
        array.ndim not in (2, 3)
        or not array.size
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
        or field not in frozen["limits"]
    ):
        raise ValueError("Expected finite sampled fields and a known field name.")

    def relative(bounds):
        # L2 errors cannot stand in for relative errors of the maximum.
        return min(
            (
                v
                for k, v in bounds.get(field, {}).items()
                if k in ("peak_relative", "worst_linf")
            ),
            default=np.inf,
        )

    allowance = relative(frozen["limits"])
    if regions is not None:
        bounds = frozen["region_limits"]
        if (
            not isinstance(regions, Mapping)
            or not regions
            or set(regions) != set(bounds)
        ):
            raise ValueError("Provide the same named regions as in calibration.")
        shape = (len(array), array.shape[-1])
        covered = np.zeros(shape, dtype=bool)
        for name, raw in regions.items():
            mask = _dense(raw)
            if mask.dtype.kind != "b" or mask.shape not in (shape, shape[1:]):
                raise ValueError("Invalid probe mask.")
            if not np.broadcast_to(mask, shape).any(axis=1).all():
                raise ValueError("Empty region for a case.")
            covered |= mask
        if not covered.all():
            raise ValueError("Regional bounds must cover all probes.")
        allowance = min(allowance, max(relative(b) for b in bounds.values()))
    if not np.isfinite(allowance):
        raise ValueError("Require peak_relative or worst_linf coverage of all probes.")
    error = frozen["bound"] * allowance
    if not 0 <= error < 1:
        raise ValueError("Cannot invert a peak allowance of 100% or more.")
    peaks = np.abs(_review_values(array)).reshape(len(array), -1).max(axis=1)
    with np.errstate(over="ignore"):
        interval = peaks[:, None] / np.array([1 + error, 1 - error])
    if not np.isfinite(interval).all() or (peaks <= 0).any():
        raise ValueError("Require positive peaks and finite bounds.")
    return interval


def threshold_clear(intervals, *, threshold, guard=0.0):
    """Are all closed intervals strictly outside an absolute decision band?

    Supply (case, 2) bounds, threshold and guard in the same units. A
    single overlap or touch requests review of the whole batch. This does
    not infer coverage, decide safety or authorize a solve.
    """
    bounds = _dense(intervals)
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 2
        or not len(bounds)
        or bounds.dtype.kind not in "iuf"
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] > bounds[:, 1])
    ):
        raise ValueError("Expected finite ordered intervals of shape (case, 2).")
    for x in (threshold, guard):
        if not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(float(x)):
            raise ValueError("Use a finite real threshold and guard.")
    threshold, guard = float(threshold), float(guard)
    left, right = threshold - guard, threshold + guard
    if guard < 0 or not np.isfinite([left, right]).all():
        raise ValueError("Require a finite band with nonnegative guard.")
    compare = bounds.astype(np.result_type(bounds.dtype, float), copy=False)
    return bool(np.all((compare[:, 1] < left) | (compare[:, 0] > right)))
