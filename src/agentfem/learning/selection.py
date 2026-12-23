# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare field predictors on identical cases without fitting on test data."""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from ..provenance import content_fingerprint, scientific_input_manifest
from ..surrogates import Prediction
from .prediction import _dense, _review_values


def _relative_norms(y, delta, peaks):
    """Keep ordinary scores bitwise replayable; rescale unsafe sums of squares."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        norms = np.linalg.norm(y, axis=1)
        error = np.linalg.norm(delta, axis=1)
        total = np.linalg.norm(norms)
        change = np.linalg.norm(error)
    # If even the largest component squares into the subnormal range, a
    # finite-looking unscaled norm can be meaningless (including zero).
    floor = np.sqrt(np.finfo(float).tiny)
    largest_error = np.max(delta, axis=1)
    if (
        np.isfinite(total)
        and np.isfinite(change)
        and np.all(peaks >= floor)
        and np.all((largest_error >= floor) | (largest_error == 0))
    ):
        return change / total, np.max(error / norms)

    # Scale the two norms independently. Squaring delta / max(y) can
    # itself underflow when the only changed case has a very small signal.
    def ratio(values, differences, scales, changes):
        nonzero = np.where(changes == 0, 1.0, changes)
        return (
            np.linalg.norm(differences / nonzero[:, None], axis=1)
            / np.linalg.norm(values / scales[:, None], axis=1)
        ) * (changes / scales)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ratios = ratio(y, delta, peaks, largest_error)
        relative = ratio(
            y.reshape(1, -1),
            delta.reshape(1, -1),
            np.array([peaks.max()]),
            np.array([largest_error.max()]),
        )[0]
    if relative == 0 and largest_error.any():
        raise ValueError("Relative field error below representable range.")
    return relative, ratios.max()


def _sample_errors(y, p):
    peaks = abs(y).max(axis=1)
    if np.any(peaks == 0):
        raise ValueError("Cannot normalize a zero reference case.")
    with np.errstate(over="ignore"):
        delta = abs(p - y)
    total, worst = _relative_norms(y, delta, peaks)
    peak_difference = abs(abs(p).max(axis=1) - peaks)
    metrics = {
        "global_l2": float(total),
        "worst_l2": float(worst),
        "peak_absolute": float(np.max(peak_difference)),
        "peak_relative": float(np.max(peak_difference / peaks)),
        "worst_linf": float(np.max(delta.max(axis=1) / peaks)),
    }
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Non-finite field score.")
    return metrics


def _aligned_points(reference, predicted, shape):
    """Check the declared sample locations, never guess a spatial pairing."""
    left, right = _dense(reference), _dense(predicted)
    cases, points = shape[0], shape[-1]
    if (
        left.ndim not in (2, 3)
        or left.shape[-1] not in (1, 2, 3)
        or left.shape[-2] != points
        or (left.ndim == 3 and left.shape[0] != cases)
        or right.shape != left.shape
        or left.dtype.kind not in "iuf"
        or left.dtype != right.dtype
        or not np.isfinite(left).all()
        or not np.array_equal(left, right)
    ):
        raise ValueError("Expected identical finite probe coordinates in field order.")
    for row in left.reshape(-1, points, left.shape[-1]):
        if len(np.unique(row, axis=0)) != points:
            raise ValueError(
                "Duplicate probe coordinates. Score separate traces separately."
            )


def sampled_field_errors(
    reference, predicted, *, regions=None, reference_points=None, predicted_points=None
):
    """Audit scalar probes (case, point) or vectors (case, channel, point).

    Regions are named Boolean masks of shape (point,) or (case, point).
    The L2 norm includes all components. Peak and infinity errors use
    component magnitudes; pass vector magnitudes to compare resultant peaks.
    Every case must have a nonempty, nonzero reference in every region.
    Pass both coordinate arrays for an exact registration check: identical
    dtype, shape (points, dimension) or (cases, points, dimension), unique
    locations within each case. This does not check units, frame or case IDs.
    With neither, the caller is responsible for the alignment.
    """
    y, p = _dense(reference), _dense(predicted)
    if (
        y.shape != p.shape
        or y.ndim not in (2, 3)
        or not y.size
        or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (p, y))
    ):
        raise ValueError("Expected matching finite real sampled fields.")
    if reference_points is not None or predicted_points is not None:
        _aligned_points(reference_points, predicted_points, y.shape)
    y, p = (_review_values(a).reshape(len(a), -1, a.shape[-1]) for a in (y, p))
    if regions is not None and not isinstance(regions, Mapping):
        raise TypeError("Expected named region masks.")
    report = {"all": _sample_errors(y.reshape(len(y), -1), p.reshape(len(p), -1))}
    for name, raw in (regions or {}).items():
        mask = _dense(raw)
        if not isinstance(name, str) or not name.strip() or name == "all":
            raise ValueError("Use nonempty region names other than 'all'.")
        if mask.dtype.kind != "b" or mask.shape not in (
            (y.shape[-1],),
            (len(y), y.shape[-1]),
        ):
            raise ValueError(f"Expected a Boolean probe mask for {name}.")
        mask = np.broadcast_to(mask, (len(y), y.shape[-1]))
        if not mask.any(axis=1).all():
            raise ValueError(f"Empty region {name} in at least one case.")
        report[name] = _sample_errors(
            np.where(mask[:, None], y, 0).reshape(len(y), -1),
            np.where(mask[:, None], p, 0).reshape(len(p), -1),
        )
    return report


def _metrics(reference, output, masks, region_limits):
    if isinstance(output, Prediction):
        if not output.in_domain or output.source == "high_fidelity_fallback":
            raise ValueError("Cannot score a fallback or out-of-domain prediction.")
        output = output.outputs
    if not isinstance(output, Mapping) or set(output) != set(reference):
        raise ValueError("Prediction must cover exactly the reference fields.")
    metrics = {}
    regional = {key: {} for key in region_limits}
    for field, expected in reference.items():
        y = _dense(expected)
        p = _dense(output[field])
        if y.ndim < 2 or not y.size or p.shape != y.shape:
            raise ValueError(f"Invalid shape for {field}.")
        selected = {
            key: masks[key] for key, bounds in region_limits.items() if field in bounds
        }
        if not selected:
            y = y.reshape(len(y), -1)
            p = p.reshape(len(y), -1)
        scores = sampled_field_errors(y, p, regions=selected)
        metrics[field] = scores.pop("all")
        for key, score in scores.items():
            regional[key][field] = score
    return metrics, regional


def _validate_limits(limits):
    if not isinstance(limits, Mapping) or not limits:
        raise ValueError("Nonempty field limits are required.")
    for name, bounds in limits.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(bounds, Mapping)
            or not bounds
            or not set(bounds)
            <= {
                "global_l2",
                "worst_l2",
                "peak_absolute",
                "peak_relative",
                "worst_linf",
            }
        ):
            raise ValueError(f"Unknown or missing limits for {name}.")
        for value in bounds.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError("Require finite nonnegative limits.")


def _snapshot(bounds):
    return {k: {m: float(v) for m, v in values.items()} for k, values in bounds.items()}


def _within(metrics, limits):
    return all(
        metrics[k][m] <= bound
        for k, bounds in limits.items()
        for m, bound in bounds.items()
    )


def _winner(reports, objective, objective_regions):
    """Keep validation-only ranking identical at selection and evidence replay."""
    group, metric = objective

    def rank(key):
        entry = reports[key]
        if objective_regions:
            return max(
                entry["regions"][r][group][metric] for r in objective_regions
            ), key
        return entry["metrics"][group][metric], key

    eligible = (key for key, report in reports.items() if report["passed"])
    return min(eligible, key=rank, default=None)


def _split_identity(label, split, masks):
    manifest = scientific_input_manifest(
        (split[1], split[2], masks), label=f"field_{label}"
    )
    if not manifest["complete"]:
        raise ValueError(f"Require fingerprintable {label} inputs.")
    return manifest["fingerprint"]


def select_field_model(
    candidates,
    *,
    validation,
    held_out,
    limits,
    objective,
    training_ids,
    load_held_out=None,
    regions=None,
    region_limits=None,
    objective_regions=(),
    validation_only=False,
    candidate_ids=None,
    expected_selection=None,
):
    """Rank fitted predictors by a single metric, then test only the winner.

    Each split is (independent group IDs, request, reference field mapping).
    Each candidate is a callable returning named arrays with case axis first.
    Supply independent group IDs (e.g. specimen or geometry, not row number).
    Limits are per field; peak_absolute measures the largest absolute component
    peak discrepancy in field units. Pass scalar magnitudes for vector peaks.
    A failed holdout never causes selection of a different candidate.
    With load_held_out, pass only the planned IDs as held_out. The loader
    receives these IDs once after selection and returns the full split.
    Optional regions(request) supplies Boolean probe masks once per evaluated
    split. region_limits maps region -> field -> metric -> limit. These gates
    always apply. With objective_regions, minimize the maximum of the objective
    metric over the named regions. To freeze a choice before generating labels,
    use validation_only=True with planned held_out IDs and no loader; such a
    result cannot be accepted. Optional candidate_ids maps every candidate to
    an immutable model/recipe identity. Supply the resulting selection_id as
    expected_selection when confirming with a deferred loader. A mismatch
    aborts before the loader is called. With candidate IDs the holdout must
    also be fingerprintable. Its input ID is separate from the selection.
    """
    if (
        not candidates
        or not limits
        or not all(isinstance(k, str) and k for k in candidates)
    ):
        raise ValueError("Named candidates and field limits are required.")
    _validate_limits(limits)
    group, metric = objective
    if metric not in limits.get(group, {}):
        raise ValueError("Rank by one of the declared field limits.")
    if region_limits is None:
        region_limits = {}
    if not isinstance(region_limits, Mapping) or bool(region_limits) != callable(
        regions
    ):
        raise ValueError(
            "Supply region_limits together with a regions(request) callable."
        )
    for region, field_limits in region_limits.items():
        if not isinstance(region, str) or not region.strip() or region == "all":
            raise ValueError("Use nonempty region names other than 'all'.")
        _validate_limits(field_limits)
        if not set(field_limits) <= set(limits):
            raise ValueError("Regional fields must have global limits.")
    if load_held_out is not None and not callable(load_held_out):
        raise TypeError("load_held_out must be callable.")
    if not isinstance(validation_only, bool) or (
        validation_only and load_held_out is not None
    ):
        raise ValueError("validation_only requires a Boolean and no held-out loader.")
    if not isinstance(objective_regions, (tuple, list)) or any(
        not isinstance(r, str) or metric not in region_limits.get(r, {}).get(group, {})
        for r in objective_regions
    ):
        raise ValueError(
            "Declare the objective metric limit for each objective region."
        )
    objective_regions = tuple(objective_regions)
    limits = _snapshot(limits)
    region_limits = {k: _snapshot(v) for k, v in region_limits.items()}
    candidates = dict(candidates)
    if candidate_ids is not None:
        if (
            not isinstance(candidate_ids, Mapping)
            or set(candidate_ids) != set(candidates)
            or not all(isinstance(v, str) and v.strip() for v in candidate_ids.values())
        ):
            raise ValueError("Provide a stable identity for every candidate.")
        candidate_ids = dict(candidate_ids)
    if expected_selection is not None and (
        candidate_ids is None
        or load_held_out is None
        or not isinstance(expected_selection, str)
        or not expected_selection.strip()
    ):
        raise ValueError(
            "Pinning a selection requires candidate IDs and a deferred loader."
        )
    deferred = validation_only or load_held_out is not None
    seen = set()
    partitions = {}
    for label, ids in (
        ("training", training_ids),
        ("validation", validation[0]),
        ("held_out", held_out if deferred else held_out[0]),
    ):
        if isinstance(ids, str):
            raise ValueError("Provide a sequence of group IDs.")
        ids = tuple(ids)
        if not ids or not all(isinstance(i, str) and i and i == i.strip() for i in ids):
            raise ValueError("Provide nonempty, trimmed string group IDs.")
        if seen.intersection(ids):
            raise ValueError("Group overlap between scientific partitions.")
        seen.update(ids)
        partitions[label] = list(ids)

    def check_reference(label, split):
        if set(split[2]) != set(limits) or any(
            len(a) != len(partitions[label]) for a in split[2].values()
        ):
            raise ValueError("Reference fields must match limits and group counts.")

    check_reference("validation", validation)
    if not deferred:
        check_reference("held_out", held_out)

    def resolve_masks(label, split):
        if not region_limits:
            return {}
        before = (
            _split_identity(label, split, {}) if candidate_ids is not None else None
        )
        raw = regions(split[1])
        if not isinstance(raw, Mapping) or set(raw) != set(region_limits):
            raise ValueError("Region masks must match the declared regions.")
        masks = {k: _dense(v).copy() for k, v in raw.items()}
        if before is not None and before != _split_identity(label, split, {}):
            raise ValueError(f"{label} data changed while resolving masks.")
        return masks

    def evaluate(predict, split, masks):
        scores, regional = _metrics(split[2], predict(split[1]), masks, region_limits)
        passed = _within(scores, limits) and all(
            _within(regional[k], bounds) for k, bounds in region_limits.items()
        )
        result = {"passed": passed, "metrics": scores}
        if regional:
            result["regions"] = regional
        return result

    masks = resolve_masks("validation", validation)
    identity = (
        _split_identity("validation", validation, masks)
        if candidate_ids is not None
        else None
    )
    reports = {}
    for k, predict in candidates.items():
        reports[k] = evaluate(predict, validation, masks)
        if identity is not None and identity != _split_identity(
            "validation", validation, masks
        ):
            raise ValueError("Validation data changed during model selection.")
    winner = _winner(reports, (group, metric), objective_regions)
    decision = {
        "selected": winner,
        "validation": reports,
        "partitions": partitions,
        "limits": limits,
        **({"region_limits": region_limits} if region_limits else {}),
        "objective": [group, metric],
        **({"objective_regions": list(objective_regions)} if objective_regions else {}),
    }
    if candidate_ids is not None:
        decision.update(candidate_ids=candidate_ids, validation_id=identity)
        selection_id = content_fingerprint(decision)
        if expected_selection is not None and selection_id != expected_selection:
            raise ValueError("Frozen selection mismatch; held-out data not loaded.")
        decision["selection_id"] = selection_id
    if winner is not None and load_held_out is not None:
        identifiers = tuple(partitions["held_out"])
        held_out = load_held_out(identifiers)
        if isinstance(held_out[0], str) or tuple(held_out[0]) != identifiers:
            raise ValueError("Deferred held-out group IDs or order differ from plan.")
        check_reference("held_out", held_out)
    test = None
    if winner is not None and not validation_only:
        test_masks = resolve_masks("held_out", held_out)
        if candidate_ids is not None:
            test_id = _split_identity("held_out", held_out, test_masks)
        test = evaluate(candidates[winner], held_out, test_masks)
        if candidate_ids is not None:
            if test_id != _split_identity("held_out", held_out, test_masks):
                raise ValueError("Held-out data changed during confirmation.")
            decision["held_out_id"] = test_id
    return {
        **decision,
        "held_out": test,
        "held_out_loaded": not deferred or test is not None,
        **({"validation_only": True} if validation_only else {}),
        "accepted": test is not None and test["passed"],
    }
