# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Link deferred predictions to the existing project transport, never to a scheduler."""

from dataclasses import dataclass
import json
from pathlib import Path

from ..provenance import content_fingerprint, _file_digest
from .fields import _name
from .routing import FieldDecision


@dataclass(frozen=True)
class FieldReview:
    """Frozen job identity. A plan is not permission to execute a project."""

    source: Path
    request_id: str
    model_id: str
    policy_id: str
    project: str
    digest: str
    assets: tuple[str, ...]
    arguments: tuple[str, ...]

    @property
    def job_id(self):
        # The digest includes argument order, entrypoint, configuration and assets.
        key = content_fingerprint(
            {
                "request": self.request_id,
                "model": self.model_id,
                "policy": self.policy_id,
                "inputs": self.digest,
            }
        )
        return "review-" + key.split(":")[1]

    def summary(self):
        """Safe to display without including paths, argument values or training data."""
        return {
            "schema": "agentfem.field-review.v1",
            "job_id": self.job_id,
            "request_id": self.request_id,
            "model_id": self.model_id,
            "policy_id": self.policy_id,
            "project": self.project,
            "digest": self.digest,
        }

    def _inputs(self):
        from .._handoff_files import inputs

        plan = inputs(self.source, self.assets, self.arguments, check_runtime=False)
        if plan["digest"] != self.digest or plan["project"] != self.project:
            raise ValueError(
                "AFM-REVIEW-CHANGED: project inputs differ from the frozen review."
            )
        return plan


def _plan(identity, project, arguments, assets):
    from .._handoff_files import inputs

    source = Path(project).resolve(strict=True)
    if isinstance(assets, str) or isinstance(arguments, str):
        raise TypeError("Supply sequences of file names and case arguments.")
    assets, arguments = tuple(assets), tuple(arguments)
    spec = inputs(source, assets, arguments, check_runtime=False)
    return FieldReview(
        source,
        _name(identity.get("request_id"), "request_id"),
        _name(identity.get("model_id"), "model_id"),
        _name(identity.get("policy_id"), "policy_id"),
        spec["project"],
        spec["digest"],
        assets,
        arguments,
    )


def _target(target):
    from .._handoff_ssh import Target

    if isinstance(target, Target):
        key = [
            target._transport,
            target.host,
            target.python,
            target.root,
            target.threads,
            None if target.config is None else _file_digest(target.config),
        ]
        return target, content_fingerprint(key)
    directory = Path(target).resolve()
    return directory, content_fingerprint(["local", str(directory)])


def _receipt(review, receipt):
    from .. import _handoff as jobs

    jobs._validate_receipt(receipt, review.job_id, review.summary())
    return receipt


def _publication(review, receipt, folder):
    from .._handoff_files import result_files

    result_files(folder, _receipt(review, receipt))
    paths = {
        name: _file_digest(folder / name) for name in ("execution.json", "result.json")
    }
    record = json.loads((folder / "result.json").read_bytes())
    if record["metadata"].get("field_request_id") != review.request_id:
        raise ValueError(
            "AFM-REVIEW-REQUEST: project published a different field request."
        )
    return record, paths


def _scientifically_checked(record):
    """A seal or a successful computation alone does not grant admission."""
    report = record.get("verification") or {}
    claims = report.get("claims") or ()
    return (
        record.get("status") == "completed"
        and report.get("computed") is True
        and report.get("acceptable") is True
        and report.get("converged") is True
        and report.get("trust_level") in {"verified", "validated"}
        and report["trust_level"] == record.get("trust_level")
        and all(c.get("status") == "passed" for c in claims)
        and any(c.get("kind") in {"verification", "validation"} for c in claims)
    )


class FieldReviews:
    """Persistent reference allowance for one controller on a trusted local disk.

    Do not share the database over a network, remove it or restore a stale copy.
    Failed and interrupted submissions retain their reservation. Network targets
    are explicitly configured by the project integrator, never by a model.
    """

    def __init__(self, ledger, *, calls, expected_ledger=None):
        """Open an existing ledger only. Pin its original ID on recovery."""
        from ._review_ledger import _ReviewLedger

        self._ledger = _ReviewLedger(ledger, calls, expected_ledger)

    @classmethod
    def create(cls, ledger, *, calls):
        """Start a controller once at a new path. No job is authorized."""
        from ._review_ledger import _ReviewLedger

        identity = _ReviewLedger.create(ledger, calls)
        return cls(ledger, calls=calls, expected_ledger=identity)

    @property
    def ledger_id(self):
        """Stable controller identity, or None for an inspection-only archive."""
        return self._ledger.identity

    @property
    def remaining(self):
        return self._ledger.remaining

    def summary(self):
        """Read local reservations, not worker status or scientific acceptance."""
        return self._ledger.summary()

    @staticmethod
    def plan(decision, project, *, arguments=(), assets=()):
        """Inspect a trusted reference project, without importing or executing it."""
        if not isinstance(decision, FieldDecision) or decision.status != "deferred":
            raise ValueError("Only deferred field decisions require a project review.")
        if decision.prediction is not None or decision.reference_calls:
            raise ValueError("An attempted reference requires a separate review.")
        return _plan(decision.summary(), project, arguments, assets)

    @staticmethod
    def restore(record, project, *, arguments=(), assets=()):
        """Rebind an archived plan to explicit inputs, without loading a model.

        This checks consistency, not the authenticity of the local archive.
        It neither spends a reservation nor grants permission to submit.
        """
        if not isinstance(record, dict):
            raise TypeError("Supply the JSON object returned by review.summary().")
        review = _plan(record, project, arguments, assets)
        if review.summary() != record:
            raise ValueError("AFM-REVIEW-CHANGED: plan or project inputs changed.")
        return review

    def submit(self, review, *, target, authorize=False):
        """Launch once after authorization, or reconnect without a new solve."""
        from .. import _handoff as jobs

        plan = review._inputs()
        target, key = _target(target)
        local = isinstance(target, Path)
        if local:
            job = jobs._job(review.source, target, review.job_id)
            errors = jobs.ProjectConfig.load(review.source).check()
            if errors:
                raise ValueError("AFM-REVIEW-PROJECT: " + "; ".join(errors))
        fresh = self._ledger.claim(review.job_id, key, authorize=authorize)
        previous, _ = self._ledger.read(review.job_id)
        if previous is not None:
            return _receipt(review, previous)
        if local:
            if not fresh and not job.exists():
                raise RuntimeError(
                    "AFM-REVIEW-UNKNOWN: no local receipt; reconcile, do not resubmit."
                )
            receipt = jobs._submit(review.source, job, plan, int(fresh), None)
        elif fresh:
            receipt = target._submit(review.source, review.job_id, plan, 1, None, None)
        else:
            receipt = target.status(review.job_id).get("receipt")
            if receipt is None:
                raise RuntimeError(
                    "AFM-REVIEW-UNKNOWN: no receipt; reconcile, do not resubmit."
                )
            # A status lookup by ID alone does not check the target controls.
            target._check_binding(receipt, review.job_id, plan, None, None)
        self._ledger.retain(review.job_id, receipt=_receipt(review, receipt))
        return receipt

    def fetch(self, review, *, target):
        """Retrieve only that run into the source project. Never submit or update latest."""
        from .. import _handoff as jobs

        review._inputs()
        target, key = _target(target)
        receipt, _ = self._ledger.read(review.job_id)
        if receipt is None:
            raise RuntimeError(
                "AFM-REVIEW-UNKNOWN: recover the original receipt first."
            )
        self._ledger.claim(review.job_id, key, authorize=False)
        destination = jobs.ProjectConfig.load(review.source).output_directory
        _receipt(review, receipt)
        if isinstance(target, Path):
            folder = jobs._fetch(
                target, receipt, destination, check_source=review._inputs
            )
        else:
            folder, _ = target._fetch(
                receipt, destination, wait=0, check_source=review._inputs
            )
        review._inputs()
        _, publication = _publication(review, receipt, folder)
        self._ledger.retain(review.job_id, publication=publication)
        return folder

    def inspect(self, review, *, check=None, decision=None, release=None):
        """Offline integrity and optional scientific decision, without a model or target.

        check(record, folder) is a trusted, project-owned acceptance test. It
        cannot promote a failed, incomplete or unverified solver result.
        For a delayed answer pass the current deferred decision (or its
        pinned summary). Supply the pinned ModelReleases view to enforce
        current admission before and after the check. Without it the result
        concerns that historical decision only.
        """
        from .._handoff_files import local
        from ..project import ProjectConfig
        from .decision_audit import _decision

        if release is not None:
            from .releases import ModelReleases

            if not isinstance(release, ModelReleases):
                raise TypeError("Provide a pinned ModelReleases view.")
            if decision is None or release.head != review.policy_id:
                raise ValueError(
                    "AFM-REVIEW-STALE: expected a current deferred decision."
                )
        if decision is not None:
            row = _decision(decision)
            if (
                row["status"] != "deferred"
                or row["reference_calls"]
                or any(
                    row[k] != getattr(review, k)
                    for k in ("request_id", "model_id", "policy_id")
                )
            ):
                raise ValueError("AFM-REVIEW-STALE: not the same deferred decision.")
        if release is not None:
            release.require(review.model_id)
        review._inputs()
        receipt, publication = self._ledger.read(review.job_id)
        if receipt is None or publication is None:
            raise RuntimeError("AFM-REVIEW-PENDING: no verified local publication.")
        _receipt(review, receipt)
        folder = local(
            ProjectConfig.load(review.source).output_directory, receipt["run_id"]
        )
        record, actual = _publication(review, receipt, folder)
        if actual != publication:
            raise ValueError("AFM-REVIEW-CHANGED: local publication no longer matches.")
        status = "unchecked"
        if not _scientifically_checked(record):
            status = "unverified"
        elif check is not None:
            accepted = check(record, folder)
            if type(accepted) is not bool:
                raise TypeError("Review check must return a boolean.")
            review._inputs()
            if (
                self._ledger.read(review.job_id) != (receipt, publication)
                or _publication(review, receipt, folder)[1] != publication
            ):
                raise ValueError(
                    "AFM-REVIEW-CHANGED: modified publication during inspection."
                )
            status = "accepted" if accepted else "inconclusive"
        if release is not None:
            release.require(review.model_id)
        return {
            **review.summary(),
            "run_id": receipt["run_id"],
            "status": status,
            "accepted": status == "accepted",
            "records": publication,
        }
