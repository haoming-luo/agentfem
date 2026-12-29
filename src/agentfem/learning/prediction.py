# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral, whole-request field prediction and explicit fallback."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from ..surrogates import OutOfDomainError, Prediction


def _check_masks(value):
    if np.ma.isMaskedArray(value):
        raise ValueError("Masked data requires an explicit mask contract.")
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple, np.ndarray)):
                _check_masks(item)


def _dense(value):
    """Never let asarray expose intentionally missing samples as measurements."""
    _check_masks(value)
    return np.asarray(value)


def _review_values(array):
    """Never report zero error because two different samples round to one."""
    with np.errstate(over="ignore", invalid="ignore"):
        values = array.astype(float, copy=False)
        if (array.dtype.kind in "iu" and array.itemsize >= 8) or array.itemsize > 8:
            if not np.array_equal(values.astype(array.dtype), array):
                raise ValueError("Field scores require values representable in float64.")
    return values


def scale_linear_response(prediction, *, load_ratios, assumption, target_in_domain):
    """Scale degree-one fields along fixed load rays with explicit justification.

    Applies only to positive ratios and a leading case axis. Callers must
    validate the target load domain separately. An uncertainty model,
    fallback solution or previously scaled result cannot be reinterpreted.
    """
    if not isinstance(prediction, Prediction):
        raise TypeError("Expected a field Prediction.")
    if not isinstance(target_in_domain, (bool, np.bool_)) or not target_in_domain:
        raise OutOfDomainError("Confirm the target load domain before scaling.")
    if not isinstance(assumption, str) or not assumption.strip():
        raise ValueError("Document the physical basis for proportional scaling.")
    if (
        not prediction.in_domain
        or prediction.source == "high_fidelity_fallback"
        or prediction.uncertainty is not None
        or "linear_response" in prediction.diagnostics
        or not prediction.outputs
    ):
        raise ValueError(
            "Only original in-domain deterministic predictions can be scaled."
        )
    ratio = _dense(load_ratios)
    if (
        ratio.ndim != 1
        or ratio.size == 0
        or ratio.dtype.kind not in "iuf"
        or not np.isfinite(ratio).all()
        or np.any(ratio <= 0)
    ):
        raise ValueError("Expected positive finite load ratios, one per case.")
    ratio = _review_values(ratio)
    outputs = {}
    for name, value in prediction.outputs.items():
        array = _dense(value)
        if (
            array.dtype.kind not in "iufc"
            or not array.size
            or not array.ndim
            or len(array) != len(ratio)
        ):
            raise ValueError(f"Invalid case axis or dtype for {name}.")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = array * ratio.reshape((-1,) + (1,) * (array.ndim - 1))
        if not np.isfinite(scaled).all():
            raise ValueError(f"Non-finite scaled field {name}.")
        outputs[name] = scaled
    diagnostics = dict(prediction.diagnostics)
    base_checks = {
        name: diagnostics.pop(name)
        for name in ("prediction_check_passed", "fallback_check_passed")
        if name in diagnostics
    }
    return Prediction(
        outputs=outputs,
        source=prediction.source,
        diagnostics={
            **diagnostics,
            "prediction_check_passed": None,
            "fallback_check_passed": None,
            "linear_response": {
                "reference_checks": base_checks,
                "load_ratios": ratio.tolist(),
                "assumption": assumption.strip(),
            },
        },
    )


def predict_fields(
    request,
    *,
    predict,
    domain,
    output_shapes,
    fallback=None,
    diagnostics=None,
    check=None,
    fallback_check=None,
    source="neural_operator",
) -> Prediction:
    """Route a batch atomically; never interpret solver exceptions as domain misses.

    The application owns the domain predicate (including topology, loading and
    units) and the exact expected shape of each physical output.
    A fallback has its own acceptance check and never re-enters routing.
    Set source explicitly when routing a non-neural field predictor.
    """
    if not callable(domain) or not callable(predict):
        raise TypeError("domain and predict must be callable.")
    if fallback is not None and not callable(fallback):
        raise TypeError("fallback must be callable.")
    if check is not None and not callable(check):
        raise TypeError("check must be callable.")
    if fallback_check is not None and (
        fallback is None or not callable(fallback_check)
    ):
        raise TypeError("fallback_check requires a fallback and a callable check.")
    if (
        not isinstance(source, str)
        or not source.strip()
        or source.strip() == "high_fidelity_fallback"
    ):
        raise ValueError("Provide a predictor source distinct from the fallback.")
    if not isinstance(output_shapes, Mapping) or not output_shapes:
        raise ValueError("Expected named output shapes.")
    shapes = {name: tuple(shape) for name, shape in output_shapes.items()}
    for name, shape in shapes.items():
        if (
            not isinstance(name, str)
            or not name
            or not shape
            or any(
                isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
                for n in shape
            )
        ):
            raise ValueError("Expected nonempty names and positive field dimensions.")
    inside = domain(request)
    if not isinstance(inside, (bool, np.bool_)):
        raise TypeError("domain must return one boolean for the entire request.")
    if not inside and fallback is None:
        raise OutOfDomainError("Field request outside domain; no fallback configured.")
    reason = None if inside else "outside_applicability_domain"
    if inside:
        outputs = _validate(predict(request), shapes)
        if check is not None:
            passed = check(request, _readonly(outputs))
            if not isinstance(passed, (bool, np.bool_)):
                raise TypeError("check must return a boolean.")
            if not passed:
                reason = "prediction_check_failed"
    if reason:
        if fallback is None:
            raise ValueError(
                "Prediction failed its independent check; no fallback configured."
            )
        outputs = _validate(fallback(request), shapes)
        if fallback_check is not None:
            passed = fallback_check(request, _readonly(outputs))
            if not isinstance(passed, (bool, np.bool_)):
                raise TypeError("fallback_check must return a boolean.")
            if not passed:
                raise ValueError("High-fidelity fallback failed its independent check.")
    return Prediction(
        outputs=outputs,
        source="high_fidelity_fallback" if reason else source.strip(),
        in_domain=bool(inside),
        diagnostics={
            **(diagnostics or {}),
            "fallback_trigger": reason,
            "predictor_source": source.strip(),
            "prediction_check_passed": (reason is None)
            if inside and check is not None
            else None,
            "fallback_check_passed": True
            if reason and fallback_check is not None
            else None,
        },
    )


def _readonly(outputs):
    # The validator may inspect the submitted fields, not repair them or
    # change the shape of the returned arrays via in-place postprocessing.
    # A plain ndarray.view() can re-enable writes via setflags; a read-only
    # memoryview blocks that without copying another complete field.
    views = {
        name: np.asarray(memoryview(array).toreadonly())
        for name, array in outputs.items()
    }
    return MappingProxyType(views)


def _validate(values, shapes):
    if not isinstance(values, Mapping) or set(values) != set(shapes):
        raise ValueError("Prediction output names differ from the field contract.")
    outputs = {}
    for name, shape in shapes.items():
        array = _dense(values[name])
        if (
            array.shape != shape
            or array.dtype.kind not in "iufc"
            or not np.isfinite(array).all()
        ):
            raise ValueError(
                f"Invalid field {name!r}: expected finite numeric shape {shape}."
            )
        # External predictors often reuse their scratch buffers on the next call.
        outputs[name] = array.copy()
    return outputs
