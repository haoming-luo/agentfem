# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent evaluation for a set of already fitted field models."""

from collections.abc import Mapping
from functools import partial
from hashlib import sha256

import numpy as np

from ..provenance import content_fingerprint, scientific_input_manifest
from .calibration import _calibration_plan, _group_ids, calibrate_field_errors
from .fields import FieldPredictor, _arrays, _conforms, _name
from .selection import select_field_model
from .submission import _Submission, _ids


def _input_id(inputs, index):
    # One physical signature fixes field order and lengths. Compare *values*
    # across dtypes and signed zeros, separately from byte-exact provenance.
    digest = sha256()
    for array in inputs.values():
        row = array[index : index + 1]
        values = np.array(row, dtype="<c16", order="C", copy=True)
        if row.dtype.kind in "iu" and row.dtype.itemsize >= 8:
            # Preserve wide integer IDs without aliasing adjacent values > 2**53.
            for j in np.flatnonzero(np.abs(values.real.ravel()) >= 2**53):
                integer = int(row.flat[j])
                if integer != int(values.real.flat[j]):
                    digest.update(f":{j}:{integer};".encode("ascii"))
        elif row.real.dtype.itemsize > 8 and not np.array_equal(values, row):
            raise ValueError("Use field inputs representable in double precision.")
        raw = values.view("<f8")
        raw[raw == 0] = 0
        digest.update(raw)
    return digest.digest()


class _ReviewInputs:
    def __init__(self, parts, signature, declared):
        self.parts = parts
        self.signature = signature
        self.groups = {}
        self.pins = {}
        if declared is None:
            return
        if not isinstance(declared, Mapping) or set(declared) != set(parts):
            raise ValueError("Declare named inputs for all four partitions.")
        for stage, ids in parts.items():
            batch = _arrays(declared[stage], signature.inputs, len(ids))
            self.check(stage, batch)
            self.pins[stage] = self._pin(batch)

    @staticmethod
    def _pin(batch):
        manifest = scientific_input_manifest(batch, label="field-review-inputs")
        if not manifest["complete"]:
            raise ValueError("Expected identifiable evaluation inputs.")
        return manifest["fingerprint"]

    def check(self, stage, batch):
        if stage in self.pins:
            if self._pin(batch) != self.pins[stage]:
                raise ValueError(f"{stage} inputs differ from declared partition.")
            return
        for index, group in enumerate(self.parts[stage]):
            key = _input_id(batch, index)
            if self.groups.setdefault(key, group) != group:
                raise ValueError("Repeated field input with different group IDs.")


class _PredictorFailure(Exception):
    def __init__(self, candidate, stage, cause):
        self.failure = dict(
            candidate=candidate, stage=stage, error_type=type(cause).__name__
        )


def _call(name, stage, operation, inputs):
    try:
        return operation(inputs)
    except Exception as exc:
        raise _PredictorFailure(name, stage, exc) from exc


def evaluate_fields(
    models,
    *,
    training_ids,
    validation,
    calibration_ids,
    test_ids,
    limits,
    objective,
    coverage,
    load_calibration,
    load_test=None,
    expected_plan=None,
    confidence=None,
    regions=None,
    region_limits=None,
    objective_regions=(),
    partition_inputs=None,
):
    """Freeze selection and calibration, then confirm on disjoint group IDs.

    Call first without load_test. Pass the returned plan_id as expected_plan
    and provide load_test in a separate confirmation. Each loader receives
    the planned tuple of group IDs and returns (IDs, named inputs, targets).
    No test access if any gate fails. Fixed candidates, not a fitting routine.
    Pass only externally reviewed training, validation and reference data.
    Optional partition_inputs maps training/validation/calibration/test
    to named arrays (no labels). Pin all four before the first prediction.
    Otherwise the training inputs are unknown and only opened splits are
    screened. Identical inputs cannot represent independent groups.
    A predictor error aborts the review and returns a failed report;
    malformed protocols and reviewer errors raise.
    """
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Provide named bound predictors.")
    models = dict(models)
    for key in models:
        _name(key, "candidate name")
    if not all(isinstance(m, FieldPredictor) for m in models.values()):
        raise TypeError("Bind all models to one field signature first.")
    signature = next(iter(models.values())).signature
    if any(m.signature.fingerprint != signature.fingerprint for m in models.values()):
        raise ValueError("Compare models for one physical signature only.")
    if any(not f.shape for f in signature.outputs):
        raise ValueError("Use at least one probe axis for sampled output fields.")
    if not callable(load_calibration) or (
        load_test is not None and not callable(load_test)
    ):
        raise TypeError("Use callable reference loaders.")
    if (load_test is None) != (expected_plan is None):
        raise ValueError("Confirmation requires both expected_plan and load_test.")
    parts = {
        "training": _group_ids(training_ids),
        "validation": _group_ids(validation[0]),
        "calibration": _group_ids(calibration_ids),
        "test": _group_ids(test_ids),
    }
    seen = set()
    for group in parts.values():
        if seen.intersection(group):
            raise ValueError("Group overlap across evaluation partitions.")
        seen.update(group)

    inputs = _ReviewInputs(parts, signature, partition_inputs)
    submissions = {k: m for k, m in models.items() if isinstance(m, _Submission)}
    if submissions:
        if not inputs.pins:
            raise ValueError("Evaluating submitted answers requires partition_inputs.")
        expected = {
            item
            for stage in ("validation", "calibration", "test")
            for item in _ids(
                signature,
                _arrays(partition_inputs[stage], signature.inputs, len(parts[stage])),
            )
        }
        if any(s.requests != expected for s in submissions.values()):
            raise ValueError("Require exactly the planned inputs in every submission.")

    def split(data, stage):
        ids = parts[stage]
        keys, x, y = data
        if _group_ids(keys) != ids:
            raise ValueError("Reference group IDs or order differ from plan.")
        arrays = _arrays(x, signature.inputs, len(ids))
        inputs.check(stage, arrays)
        return ids, arrays, signature.validate_outputs(y, count=len(ids))

    valid = split((parts["validation"], validation[1], validation[2]), "validation")
    if len(valid[0]) < 2:
        raise ValueError("Provide at least two validation cases.")
    limits, region_limits, *_ = _calibration_plan(
        parts["calibration"], limits, coverage, confidence, regions, region_limits
    )
    if set(limits) != set(valid[2]):
        raise ValueError("All reference fields require limits.")
    identities = {k: m.model_id for k, m in models.items()}
    if len(set(identities.values())) != len(identities):
        raise ValueError("Use distinct candidate revisions.")
    result = {
        "schema": "agentfem.field-evaluation.v1",
        "signature": signature.summary(),
        "partitions": {k: list(v) for k, v in parts.items()},
        "models": identities,
        "coverage": float(coverage),
        "confidence": None if confidence is None else float(confidence),
        "selection": None,
        "calibration": None,
        "test": None,
        "accepted": False,
    }
    if inputs.pins:
        result["partition_inputs"] = inputs.pins
    if submissions:
        result["submissions"] = {k: m.evidence() for k, m in submissions.items()}

    def review():
        checks = {
            k: _call(k, "conformance", model.check, valid[1])
            for k, model in models.items()
        }
        result["conformance"] = checks
        request_id = scientific_input_manifest(valid[1], label="field-check")[
            "fingerprint"
        ]
        if not all(
            _conforms(
                c,
                model_id=identities[k],
                count=len(parts["validation"]),
                outputs=set(valid[2]),
            )
            and c.get("request_id") == request_id
            for k, c in checks.items()
        ):
            return {**result, "status": "incompatible"}
        selection = select_field_model(
            {k: partial(_call, k, "validation", model) for k, model in models.items()},
            training_ids=parts["training"],
            validation=valid,
            held_out=parts["test"],
            limits=limits,
            objective=objective,
            regions=regions,
            region_limits=region_limits,
            objective_regions=objective_regions,
            candidate_ids=identities,
            validation_only=True,
        )
        result["selection"] = selection
        winner = selection["selected"]
        if winner is None:
            return {**result, "status": "no_candidate"}
        stage = "calibration"

        def model(request):
            return _call(winner, stage, models[winner], request)

        options = dict(
            model_id=identities[winner],
            development_ids=parts["training"] + parts["validation"],
            calibration=split(load_calibration(parts["calibration"]), "calibration"),
            limits=limits,
            coverage=coverage,
            confidence=confidence,
            regions=regions,
            region_limits=region_limits,
        )
        receipt = calibrate_field_errors(model, **options)
        result["calibration"] = receipt
        if not receipt["within_limits"]:
            return {**result, "status": "calibration_failed"}
        result["plan_id"] = content_fingerprint(result)
        if load_test is None:
            return {**result, "status": "frozen"}
        if expected_plan != result["plan_id"]:
            raise ValueError("Frozen plan changed; test labels have not been opened.")

        def held_out(ids):
            nonlocal stage
            stage = "test"
            return split(load_test(ids), "test")

        confirmed = calibrate_field_errors(
            model,
            **options,
            expected_calibration=receipt["calibration_id"],
            held_out=parts["test"],
            load_held_out=held_out,
        )
        test = confirmed["held_out"]
        passed = not test["outside_limits"] and test["observed_coverage"] >= coverage
        result.update(
            test=test, accepted=passed, status="passed" if passed else "test_failed"
        )
        result["evaluation_id"] = content_fingerprint(result)
        return result

    try:
        return review()
    except _PredictorFailure as exc:
        return {**result, "status": "predictor_failed", "failure": exc.failure}
