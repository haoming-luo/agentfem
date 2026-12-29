# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-case decision evidence for independent requests; no automatic job submission."""

from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter

import numpy as np

from ..surrogates import Prediction
from .fields import FieldPredictor, _arrays, _name
from .submission import _Submission
from .prediction import _readonly, predict_fields


class SolveBudget:
    """Explicit process-local allowance, counted at entry to a reference call.

    Share one object across requests. A failed attempt still consumes a slot.
    This is not a cluster quota or a durable job ledger.
    """

    def __init__(self, calls: int):
        if type(calls) is not int or calls < 0:
            raise ValueError("Use a nonnegative integer reference allowance.")
        self._limit = calls
        self._used = 0
        self._lock = Lock()
        self._token = object()

    @property
    def remaining(self):
        with self._lock:
            return self._limit - self._used

    def summary(self):
        """Return a snapshot of the process-local allowance, not authorization."""
        with self._lock:
            return {"limit": self._limit, "used": self._used}

    def _reserve(self):
        with self._lock:
            if self._used >= self._limit:
                return False
            self._used += 1
            return True


@dataclass(frozen=True)
class FieldDecision:
    """One direct prediction, checked reference result, abstention or failure."""

    status: str
    reason: str
    request_id: str
    model_id: str
    policy_id: str
    reference_id: str | None
    reference_calls: int
    elapsed_seconds: float
    prediction: Prediction | None
    error_type: str | None = None
    # Only for detecting accidental cross-run mixing in record_fields.
    # Not retained in the archive and not a transferable permission.
    _budget_token: object | None = field(default=None, repr=False, compare=False)

    def summary(self):
        return {
            "schema": "agentfem.field-decision.v1",
            "status": self.status,
            "reason": self.reason,
            "request_id": self.request_id,
            "model_id": self.model_id,
            "policy_id": self.policy_id,
            "reference_id": self.reference_id,
            "reference_calls": self.reference_calls,
            "elapsed_seconds": self.elapsed_seconds,
            "source": None if self.prediction is None else self.prediction.source,
            "error_type": self.error_type,
        }


class _Defer(Exception):
    pass


def route_fields(
    request,
    *,
    model: FieldPredictor,
    domain,
    check,
    policy_id: str,
    reference: FieldPredictor | None = None,
    reference_check=None,
    budget: SolveBudget | None = None,
) -> FieldDecision:
    """Screen exactly one case. A reference callable alone grants no permission.

    Use a policy identity pinned by the caller to the applicable limits and
    checks. Keep explicit control over all solver calls. For batched inference
    with an existing all-or-nothing fallback use predict_fields instead.
    Invalid contracts raise before evaluation. Execution errors have no answer.
    """
    start = perf_counter()
    if isinstance(model, _Submission) or isinstance(reference, _Submission):
        raise ValueError("Submitted answers are for evaluation, not deployment.")
    if (
        not isinstance(model, FieldPredictor)
        or not callable(domain)
        or not callable(check)
    ):
        raise TypeError("Provide a bound field model, domain and independent check.")
    _name(policy_id, "policy identity")
    if budget is not None and not isinstance(budget, SolveBudget):
        raise TypeError("Expected an explicit SolveBudget.")
    if reference is not None:
        if not isinstance(reference, FieldPredictor) or not callable(reference_check):
            raise TypeError("A bound reference requires its own check.")
        if reference.signature.fingerprint != model.signature.fingerprint:
            raise ValueError("Incompatible reference signature.")
        if reference.model_id == model.model_id:
            raise ValueError("Use distinct model and reference identities.")
    elif reference_check is not None:
        raise ValueError("Unexpected reference check without a reference.")
    values = _arrays(request, model.signature.inputs, 1)
    model_id = model.model_id
    ref_id = reference.model_id if reference is not None else None
    request_id = model.signature.request_id(values)
    calls = 0
    stage = "domain"
    trigger = "outside_applicability_domain"

    def answer(status, reason, prediction=None, error=None):
        return FieldDecision(
            status,
            reason,
            request_id,
            model_id,
            policy_id,
            ref_id,
            calls,
            perf_counter() - start,
            prediction,
            error,
            _budget_token=budget._token if budget is not None else None,
        )

    def predict(_):
        nonlocal stage, trigger
        stage = "prediction"
        trigger = "prediction_check_failed"
        return model(_readonly(values))

    def screen(_, outputs):
        nonlocal stage
        stage = "prediction_check"
        return check(_readonly(values), outputs)

    def solve(_):
        nonlocal stage, calls
        if reference is None:
            raise _Defer("reference_unavailable")
        if budget is None:
            raise _Defer("authorization_required")
        if not budget._reserve():
            raise _Defer("budget_exhausted")
        calls = 1
        stage = "reference"
        return reference(_readonly(values))

    def verify(_, outputs):
        nonlocal stage
        stage = "reference_check"
        result = reference_check(_readonly(values), outputs)
        if isinstance(result, (bool, np.bool_)) and not result:
            raise _Defer("reference_inconclusive")
        return result

    try:
        prediction = predict_fields(
            _readonly(values),
            predict=predict,
            source=model_id,
            output_shapes={f.name: (1, *f.shape) for f in model.signature.outputs},
            domain=domain,
            check=screen,
            fallback=solve,
            fallback_check=verify,
        )
        if model.model_id != model_id or (
            reference is not None and reference.model_id != ref_id
        ):
            raise ValueError("Model identity changed.")
    except _Defer as exc:
        return answer("deferred", str(exc))
    except Exception as exc:
        return answer("failed", stage + "_exception", error=type(exc).__name__)
    return (
        answer("reference", trigger, prediction)
        if calls
        else answer("direct", "checks_passed", prediction)
    )
