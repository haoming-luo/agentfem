# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Answers for exact replay, not deployable models or a new storage format."""

from dataclasses import dataclass

import numpy as np

from ..provenance import content_fingerprint
from .fields import FieldPredictor, _conforms, _model_id, _name


@dataclass(frozen=True)
class _Submission(FieldPredictor):
    fingerprint: str
    author_revision: str
    author_model_id: str
    requests: frozenset
    sampled: bool

    def evidence(self):
        return {
            "dataset": self.fingerprint,
            "author_model_id": self.author_model_id,
            "author_revision": self.author_revision,
            "scope": "submitted_answers_only",
            **({"source": "sampled_fields"} if self.sampled else {}),
        }

    def submit(self, request):
        raise ValueError("Cannot submit a replay as a new prediction.")


def _ids(signature, inputs):
    count = len(next(iter(inputs.values())))
    return tuple(
        signature.request_id({k: v[i : i + 1] for k, v in inputs.items()})
        for i in range(count)
    )


def _requests(signature, request):
    inputs = signature._inputs(request, minimum=2)
    ids = _ids(signature, inputs)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate request; submit each input exactly once.")
    return inputs, ids


def submit(model, request):
    inputs, ids = _requests(model.signature, request)
    checks, answers = model._check(inputs)
    if not _conforms(
        checks,
        model_id=model.model_id,
        count=len(ids),
        outputs={f.name for f in model.signature.outputs},
    ):
        raise ValueError("Batch independence check failed.")
    return _dataset(
        model.signature, ids, inputs, answers, model.revision, author_checks=checks
    )


def submit_samples(signature, request, outputs, revision):
    inputs, ids = _requests(signature, request)
    answers = signature.validate_outputs(outputs, count=len(ids))
    return _dataset(signature, ids, inputs, answers, revision, source="sampled_fields")


def _dataset(signature, ids, inputs, answers, revision, **origin):
    from ..datasets import ScientificFieldDataset

    return ScientificFieldDataset(
        case_ids=ids,
        fields={**inputs, **answers},
        encodings=signature.inputs + signature.outputs,
        name="field_submission",
        metadata={
            "signature": signature.fingerprint,
            "revision": revision,
            "model_id": _model_id(signature, revision),
            **origin,
        },
    )


def bind_submission(signature, dataset, expected):
    from ..datasets import ScientificFieldDataset

    if (
        not isinstance(dataset, ScientificFieldDataset)
        or dataset.fingerprint != expected
    ):
        raise ValueError("Expected a reviewed field dataset fingerprint.")
    record = dataset.metadata
    if record.get("signature") != signature.fingerprint:
        raise ValueError("Incompatible submission signature.")
    sampled = record.get("source") == "sampled_fields"
    origin = "source" if sampled else "author_checks"
    if (
        dataset.name != "field_submission"
        or dataset.masks
        or dataset.parameters
        or dataset.coordinates
        or any(dataset.case_metadata)
        or set(record) != {"signature", "revision", "model_id", origin}
        or content_fingerprint(dataset.encodings)
        != content_fingerprint(
            [f.summary() for f in signature.inputs + signature.outputs]
        )
    ):
        raise ValueError("Unexpected submission fields or encodings.")

    def read(fields):
        return {f.name: dataset.fields[f.name] for f in fields}

    x, ids = _requests(signature, read(signature.inputs))
    y = signature.validate_outputs(read(signature.outputs), count=dataset.case_count)
    if dataset.case_ids != ids:
        raise ValueError("Mismatched request identities in submission.")
    positions = {key: i for i, key in enumerate(ids)}

    def replay(inputs):
        try:
            rows = [positions[key] for key in _ids(signature, inputs)]
        except KeyError:
            raise ValueError("Exact input not submitted.") from None
        return {k: v[rows] for k, v in y.items()}

    revision = _name(record["revision"], "submission revision")
    original = FieldPredictor(signature, revision, replay)
    if record["model_id"] != original.model_id or dataset.fingerprint != expected:
        raise ValueError("Inconsistent submission identity.")
    # Validate the structure, identity and input hash of the claimed checks.
    # Agreement on a replay cannot independently attest the author's runtime.
    if not sampled and content_fingerprint(original.check(x)) != content_fingerprint(
        record["author_checks"]
    ):
        raise ValueError("Inconsistent submission conformance record.")
    return _Submission(
        signature,
        "replay:" + expected,
        replay,
        expected,
        revision,
        original.model_id,
        frozenset(ids),
        sampled,
    )


def read_submission(signature, directory, requests, expected, max_bytes):
    from ..datasets._field_exchange import read_answers

    _, ids = _requests(signature, requests)
    data = read_answers(directory, signature, ids, expected, max_bytes)
    return bind_submission(signature, data, expected)
