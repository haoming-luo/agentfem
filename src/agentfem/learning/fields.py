# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A framework-neutral boundary for user-owned, case-independent field maps."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
from types import MappingProxyType

import numpy as np

from ..provenance import content_fingerprint, scientific_input_manifest
from ..surrogates import FieldEncoding
from .prediction import _readonly, _validate

_CHECK_RTOL = 1e-7
_CHECK_ATOL = 0.0


def _conforms(row, *, model_id, count, outputs):
    """Only the fixed batch protocol is eligible for review and release."""
    if not isinstance(row, dict):
        return False
    checks = row.get("checks")
    return (
        row.get("schema") == "agentfem.field-conformance.v1"
        and row.get("model_id") == model_id
        and row.get("compatible") is True
        and type(row.get("count")) is int
        and row["count"] == count >= 2
        and type(row.get("rtol")) in (int, float)
        and row["rtol"] == _CHECK_RTOL
        and type(row.get("atol")) in (int, float)
        and row["atol"] == _CHECK_ATOL
        and isinstance(checks, dict)
        and set(checks) == {"repeat", "reverse", "individual"}
        and all(
            isinstance(group, dict)
            and set(group) == outputs
            and all(v is True for v in group.values())
            for group in checks.values()
        )
    )


def _name(value, label):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"Expected a nonempty, trimmed {label}.")
    return value


def _model_id(signature, revision):
    return content_fingerprint(
        {
            "signature": signature.fingerprint,
            "revision": _name(revision, "model revision"),
        }
    )


class FieldBoundsError(ValueError):
    """A finite real field violated a declared physical bound. No repair applied."""

    def __init__(self, name, case, side):
        self.field = name
        self.case = case
        self.side = side
        super().__init__(name, case, side)

    def __str__(self):
        return (
            f"Output {self.field!r} violates its {self.side} bound at case {self.case}."
        )


def _output_bounds(bounds, outputs):
    if not isinstance(bounds, Mapping) or not set(bounds) <= {f.name for f in outputs}:
        raise ValueError("Declare bounds only for named outputs.")
    result = {}
    for name, pair in bounds.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected (lower, upper) for each bounded field.")
        for value in pair:
            if value is not None and (
                type(value) not in (int, float)
                or (type(value) is int and abs(value) > 2**53)
                or not np.isfinite(value)
            ):
                raise ValueError("Use finite JSON bounds, or None for an open end.")
        lo, hi = pair
        if (lo is None and hi is None) or (
            lo is not None and hi is not None and lo > hi
        ):
            raise ValueError("Declare at least one bound and require lower <= upper.")
        result[name] = tuple(None if x is None else float(x) for x in pair)
    return MappingProxyType(result)


@dataclass(frozen=True, kw_only=True)
class FieldSignature:
    """Physical inputs and outputs, excluding the leading batch dimension.

    Explicit units (including '1' for dimensionless data) and sample layout
    are required. Use metadata to declare e.g. location and reference frame.
    The layout ID identifies a sampling convention, not a particular batch.
    Optional output_bounds are inclusive, in each real field's own units.
    They apply to every sample and component, not just averages or peaks.
    """

    inputs: tuple[FieldEncoding, ...]
    outputs: tuple[FieldEncoding, ...]
    layout: str
    output_bounds: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    _id: str = field(init=False, repr=False)

    def __post_init__(self):
        _name(self.layout, "layout")
        names = set()
        for side, roles in (
            ("inputs", {"input", "condition", "coordinate"}),
            ("outputs", {"output"}),
        ):
            fields = tuple(getattr(self, side))
            if not fields:
                raise ValueError(f"Missing {side}.")
            for f in fields:
                if not isinstance(f, FieldEncoding) or f.role not in roles:
                    raise ValueError(f"Unexpected {side} field role.")
                if f.name in names or f.shape is None or not f.unit:
                    raise ValueError(
                        "Use unique names, explicit field shapes and units."
                    )
                if f.components and (not f.shape or len(f.components) != f.shape[0]):
                    raise ValueError(
                        "The first field axis must match its named components."
                    )
                names.add(f.name)
            object.__setattr__(self, side, fields)
        object.__setattr__(
            self, "output_bounds", _output_bounds(self.output_bounds, self.outputs)
        )
        object.__setattr__(self, "_id", content_fingerprint(self.summary()))

    def summary(self):
        result = {
            "schema": "agentfem.field-signature.v1",
            "layout": self.layout,
            "inputs": [x.summary() for x in self.inputs],
            "outputs": [x.summary() for x in self.outputs],
        }
        if self.output_bounds:
            result["schema"] = "agentfem.field-signature.v2"
            result["output_bounds"] = dict(self.output_bounds)
        # Return a detached, portable record and reject executable metadata.
        return json.loads(json.dumps(result, allow_nan=False, sort_keys=True))

    @property
    def fingerprint(self):
        if content_fingerprint(self.summary()) != self._id:
            raise ValueError("Field metadata changed after declaration.")
        return self._id

    def request_id(self, request):
        """Identify one physical request, independent of the predictor and policy."""
        values = _arrays(request, self.inputs, 1)
        identity = scientific_input_manifest(values, label="field-request")
        if not identity["complete"]:
            raise ValueError("Expected identifiable field inputs.")
        return content_fingerprint(
            {"inputs": identity["fingerprint"], "signature": self.fingerprint}
        )

    def __reduce__(self):
        # Multiprocessing must not serialize a mapping proxy or executable state.
        record = self.summary()
        if content_fingerprint(record) != self._id:
            raise ValueError("Field metadata changed after declaration.")
        return type(self).from_summary, (record,)

    @classmethod
    def from_summary(cls, record):
        """Inspect a JSON signature without importing its model."""
        if not isinstance(record, Mapping) or record.get("schema") not in (
            "agentfem.field-signature.v1",
            "agentfem.field-signature.v2",
        ):
            raise ValueError("Unsupported field signature.")
        signature = cls(
            layout=record["layout"],
            inputs=tuple(FieldEncoding(**f) for f in record["inputs"]),
            outputs=tuple(FieldEncoding(**f) for f in record["outputs"]),
            output_bounds=record.get("output_bounds", {}),
        )
        if content_fingerprint(record) != signature.fingerprint:
            raise ValueError("Non-canonical field signature.")
        return signature

    def validate_outputs(self, values, *, count):
        """Return checked copies, or reject the entire batch without clipping."""
        _ = self.fingerprint
        if type(count) is not int or count <= 0:
            raise ValueError("Expected a positive case count.")
        return self._outputs(values, count)

    def _outputs(self, values, count):
        arrays = _arrays(values, self.outputs, count)
        for name, (lo, hi) in self.output_bounds.items():
            array = arrays[name]
            if np.iscomplexobj(array):
                raise ValueError(f"Bounded output {name!r} must be real.")
            # Preserve the declared threshold: NumPy weak-scalar comparison
            # can round a Python float to the field's single precision.
            if lo is not None and array.min().item() < lo:
                raise FieldBoundsError(
                    name, int(array.argmin()) // array[0].size, "lower"
                )
            if hi is not None and array.max().item() > hi:
                raise FieldBoundsError(
                    name, int(array.argmax()) // array[0].size, "upper"
                )
        return arrays

    def bind(self, predict, *, revision, signature):
        """Compare the model's declaration to this problem before any execution."""
        if (
            not isinstance(signature, FieldSignature)
            or signature.fingerprint != self.fingerprint
        ):
            raise ValueError("Incompatible physical field signature.")
        return FieldPredictor(self, revision, predict)

    def bind_submission(self, dataset, *, expected_fingerprint):
        """Replay an exact collection of answers for evaluation only.

        No executable model is loaded. Supply an independently recorded
        dataset fingerprint, not one recomputed from the incoming files.
        """
        from .submission import bind_submission

        return bind_submission(self, dataset, expected_fingerprint)

    def read_submission(self, directory, *, requests, expected_fingerprint, max_bytes):
        """Read a small answer-only exchange for the reviewer's exact requests.

        Supply the published requests, independent dataset fingerprint and a
        byte limit for the manifest plus the larger of on-disk and expanded
        archive size. Use a dedicated, stable local directory from a trusted
        partner. This bounds the payload, not process memory or authenticity.
        """
        from .submission import read_submission

        return read_submission(
            self, directory, requests, expected_fingerprint, max_bytes
        )

    def submit_samples(self, request, outputs, *, revision):
        """Package already sampled fields; do not claim a callable was tested.

        Provide each public input exactly once and outputs in the same order,
        in the declared layout and units. Only for data-only evaluation.
        """
        from .submission import submit_samples

        return submit_samples(self, request, outputs, revision)

    def _inputs(self, request, *, minimum):
        if not isinstance(request, Mapping) or not request:
            raise ValueError("Provide named, batched fields.")
        shape = np.shape(next(iter(request.values())))
        if not shape or not shape[0]:
            raise ValueError("Expected a nonempty case dimension.")
        if shape[0] < minimum:
            raise ValueError(f"Supply at least {minimum} cases.")
        return _arrays(request, self.inputs, shape[0])


def _arrays(values, fields, count):
    shapes = {f.name: (count, *f.shape) for f in fields}
    if not isinstance(values, Mapping) or set(values) != set(shapes):
        raise ValueError("Expected the declared field names.")
    return _validate(values, shapes)


@dataclass(frozen=True)
class FieldPredictor:
    """Checked callable returned by FieldSignature.bind. No model serialization."""

    signature: FieldSignature
    revision: str
    _predict: Callable = field(repr=False)

    def __post_init__(self):
        _name(self.revision, "model revision")
        if not isinstance(self.signature, FieldSignature) or not callable(
            self._predict
        ):
            raise TypeError("Expected a signature and callable model.")

    @property
    def model_id(self):
        return _model_id(self.signature, self.revision)

    def _inputs(self, request, *, minimum):
        return self.signature._inputs(request, minimum=minimum)

    def __call__(self, request):
        before = self.model_id
        inputs = self._inputs(request, minimum=1)
        result = self._predict(_readonly(inputs))
        outputs = self.signature._outputs(result, len(next(iter(inputs.values()))))
        if before != self.model_id:
            raise ValueError("Model identity changed during prediction.")
        return outputs

    def check(self, request, *, rtol=_CHECK_RTOL, atol=_CHECK_ATOL):
        """Probe batch independence. Custom tolerances are diagnostic only."""
        return self._check(request, rtol=rtol, atol=atol)[0]

    def submit(self, request):
        """Capture checked answers to a small, public input set without weights."""
        from .submission import submit

        return submit(self, request)

    def _check(self, request, *, rtol=_CHECK_RTOL, atol=_CHECK_ATOL):
        for tol in (rtol, atol):
            if (
                isinstance(tol, bool)
                or not isinstance(tol, (int, float))
                or not np.isfinite(tol)
                or tol < 0
            ):
                raise ValueError("Use finite nonnegative tolerances.")
        request = self._inputs(request, minimum=2)
        n = len(next(iter(request.values())))
        manifest = scientific_input_manifest(request, label="field-check")
        if not manifest["complete"]:
            raise ValueError("Unidentified test inputs.")
        first = self(request)
        checks = {}
        for label, slices in (
            ("repeat", (slice(None),)),
            ("reverse", (slice(None, None, -1),)),
            ("individual", (slice(i, i + 1) for i in range(n))),
        ):
            checks[label] = dict.fromkeys(first, True)
            for s in slices:
                output = self({k: v[s] for k, v in request.items()})
                for name, expected in first.items():
                    checks[label][name] &= bool(
                        np.allclose(output[name], expected[s], rtol=rtol, atol=atol)
                    )
                del output
        return {
            "schema": "agentfem.field-conformance.v1",
            "model_id": self.model_id,
            "request_id": manifest["fingerprint"],
            "count": n,
            "rtol": rtol,
            "atol": atol,
            "checks": checks,
            "compatible": all(all(row.values()) for row in checks.values()),
        }, first
