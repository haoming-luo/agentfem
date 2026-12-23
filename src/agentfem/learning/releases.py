# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""An opt-in local deployment journal. No model code, weights or labels stored."""

from contextlib import closing
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import sqlite3

from ..provenance import content_fingerprint
from ._field_gate import field_receipt
from .fields import _name


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError("Expected a canonical content fingerprint.")
    return value


def _state(events):
    """Validate all transitions, including when replaying an offline snapshot."""
    if not events or not all(isinstance(item, dict) for item in events):
        raise ValueError("Empty model journal.")
    root = events[0]
    if root != {
        "schema": "agentfem.model-releases.v1",
        "project": _name(root.get("project"), "project"),
        "policy_id": _name(root.get("policy_id"), "policy identity"),
    }:
        raise ValueError("Unexpected model journal header.")
    head = content_fingerprint(root)
    active = contract = evidence = None
    withdrawn = set()
    approved = set()
    for event in events[1:]:
        if event.get("previous") != head:
            raise ValueError("Broken model release history.")
        model = _digest(event.get("model_id"))
        if model in withdrawn:
            raise ValueError("A withdrawn model cannot be used again.")
        action = event.get("action")
        if action == "activate":
            if set(event) != {
                "previous",
                "action",
                "model_id",
                "contract_id",
                "evidence_id",
            }:
                raise ValueError("Unexpected model release record.")
            candidate = _digest(event["contract_id"])
            evidence = _digest(event["evidence_id"])
            if contract is not None and candidate != contract:
                raise ValueError("Physical contract or evaluation criteria changed.")
            if active == model:
                raise ValueError("This model is already active.")
            approved.add(model)
            contract, active = candidate, model
        elif action == "withdraw":
            if set(event) != {"previous", "action", "model_id", "reason"}:
                raise ValueError("Unexpected withdrawal record.")
            _name(event["reason"], "withdrawal reason")
            if model not in approved:
                raise ValueError("Unknown model revision.")
            withdrawn.add(model)
            if active == model:
                active = evidence = None
        else:
            raise ValueError("Unknown release transition.")
        head = content_fingerprint(event)
    return {
        **root,
        "head": head,
        "active": active,
        "evidence_id": evidence,
        "withdrawn": sorted(withdrawn),
        "contract_id": contract,
        "events": events,
    }


def _read(db, expected):
    events = []
    for index, payload in db.execute(
        "SELECT ordinal, payload FROM model_events ORDER BY ordinal"
    ):
        if index != len(events):
            raise ValueError("Missing release event.")
        events.append(json.loads(payload))
    state = _state(events)
    if state["head"] != expected:
        raise ValueError("AFM-MODEL-STALE: release head changed or archive truncated.")
    return state


def _insert(db, index, event):
    db.execute(
        "INSERT INTO model_events VALUES (?, ?)",
        (index, json.dumps(event, sort_keys=True, allow_nan=False)),
    )


@dataclass(frozen=True)
class ModelReleases:
    """A pinned view of a project's opt-in model channel on trusted local disk.

    Keep the head independently. Every mutation returns a NEW view; stale
    clients fail closed. One controller, not a distributed revocation service.
    """

    path: Path
    head: str

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path).resolve(strict=True))
        _digest(self.head)
        self.summary()

    @classmethod
    def create(cls, path, *, project, policy_id):
        """Initialize an empty, inactive channel. Never reset an existing one."""
        event = {
            "schema": "agentfem.model-releases.v1",
            "project": _name(project, "project"),
            "policy_id": _name(policy_id, "policy identity"),
        }
        path = Path(path).absolute()
        with path.open("xb"):
            pass
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE model_events (ordinal INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
            )
            _insert(db, 0, event)
        return cls(path, content_fingerprint(event))

    @staticmethod
    def replay(summary, *, expected_head, decision=None, evaluation=None):
        """Verify history, optionally locate one earlier field admission.

        Match by policy revision, not by name, file date or current model.
        Returns metadata, never an executable authorization or new prediction.
        """
        record = json.loads(json.dumps(summary, allow_nan=False))
        if not isinstance(record, dict) or not isinstance(record.get("events"), list):
            raise ValueError("Expected a model journal summary.")
        checked = _state(record["events"])
        if checked != record or checked["head"] != _digest(expected_head):
            raise ValueError("Inconsistent historical release or unexpected head.")
        if decision is not None:
            from .decision_audit import _decision

            row = _decision(decision)
            events = checked["events"]
            for i, event in enumerate(events):
                if content_fingerprint(event) == row["policy_id"]:
                    checked = _state(events[: i + 1])
                    break
            else:
                raise ValueError("Decision not found in this release history.")
            if row["model_id"] != checked["active"]:
                raise ValueError("Decision model not active at this revision.")
        if evaluation is not None:
            model, contract, _ = field_receipt(
                evaluation, expected=checked["evidence_id"]
            )
            if model != checked["active"] or contract != checked["contract_id"]:
                raise ValueError("Evaluation does not match this revision.")
        return checked

    def summary(self):
        """Read the current journal without executing any model or touching a job."""
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            return _read(db, self.head)

    def _append(self, action, model_id, **data):
        event = {"previous": self.head, "action": action, "model_id": model_id, **data}
        with (
            closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True)) as db,
            db,
        ):
            db.execute("BEGIN IMMEDIATE")
            events = _read(db, self.head)["events"]
            _state([*events, event])
            _insert(db, len(events), event)
        return ModelReleases(self.path, content_fingerprint(event))

    def activate_fields(self, report, *, expected_evaluation):
        """Select the confirmed live winner. Recheck original evidence on rollback."""
        model, contract, evaluation = field_receipt(
            report, expected=_digest(expected_evaluation)
        )
        return self._append(
            "activate", model, contract_id=contract, evidence_id=evaluation
        )

    @staticmethod
    def review_material(path, *, expected_seal, check):
        """Read a sealed material evaluation without a provider or live journal.

        Returns the three identities for comparison to historical events.
        This is not permission to execute a model.
        """
        from ._material_gate import material_receipt

        pin = _digest(expected_seal)
        model, contract = material_receipt(path, pin, check)
        return {"model_id": model, "contract_id": contract, "evidence_id": pin}

    def activate_material(self, path, *, expected_seal, check):
        """Require a pinned, verified material run AND a project-owned check.

        check(record) must cover the intended paths, tangent and solver use.
        No provider is loaded; the journal stores no local paths.
        """
        receipt = self.review_material(path, expected_seal=expected_seal, check=check)
        return self._append("activate", **receipt)

    def require_material(self, material):
        """Match a bound material plus runtime before a solve and before publication."""
        from ._material_gate import material_identity
        from .constitutive import LearnedConstitutiveMaterial

        if not isinstance(material, LearnedConstitutiveMaterial):
            raise TypeError("Provide a bound learned constitutive material.")
        evidence = material.evidence(runtime=material.runtime_evidence())
        return self.require(material_identity(evidence))

    def withdraw(self, model_id, *, reason):
        """Permanently bar this identity here. No implicit switch or solve."""
        return self._append("withdraw", model_id, reason=reason)

    def require(self, model_id):
        """Check a current admission before running an already trusted implementation."""
        if self.summary()["active"] != _digest(model_id):
            raise PermissionError(
                "AFM-MODEL-INACTIVE: model is not active for this release."
            )
        return self.head

    def route(self, request, *, model, **options):
        """As route_fields, pinning the full release as the policy of this decision.

        A revocation during execution cannot cancel work already in flight.
        It prevents handing back that result. Reservations remain consumed.
        """
        from .fields import FieldPredictor
        from .routing import route_fields

        if not isinstance(model, FieldPredictor):
            raise TypeError("Provide a live field predictor.")
        current = self.summary()
        if current["active"] != model.model_id:
            raise PermissionError(
                "AFM-MODEL-INACTIVE: model is not active for this release."
            )
        reference = options.get("reference")
        if (
            isinstance(reference, FieldPredictor)
            and reference.model_id in current["withdrawn"]
        ):
            raise PermissionError("AFM-MODEL-INACTIVE: withdrawn reference.")
        decision = route_fields(request, model=model, policy_id=self.head, **options)
        try:
            self.require(decision.model_id)
        except (ValueError, PermissionError, OSError, sqlite3.Error) as exc:
            return replace(
                decision,
                status="failed",
                prediction=None,
                reason="release_changed",
                error_type=type(exc).__name__,
            )
        return decision

    def record_fields(
        self,
        result,
        decisions,
        *,
        expected_requests,
        evaluation,
        budget=None,
        direct_checks=None,
    ):
        """Attach one field cohort to a SimulationResult and return its record ID.

        Use the same release and dedicated SolveBudget for all requests.
        Record after all calls finish, before changing the release. Retain
        the ID separately; no fields are copied or marked verified.
        """
        from .field_run import record_fields

        return record_fields(
            self,
            result,
            decisions,
            expected_requests=expected_requests,
            evaluation=evaluation,
            budget=budget,
            direct_checks=direct_checks,
        )
