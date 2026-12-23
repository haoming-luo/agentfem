# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Read finished campaigns without executing project code."""

from dataclasses import replace
import json
from math import isfinite
from pathlib import Path

from ..provenance import content_fingerprint
from .core import (
    CAMPAIGN_SCHEMA,
    CAMPAIGN_SCHEMA_VERSION,
    CampaignCase,
    CaseRunRecord,
    _load_completed_record,
    case_id,
)


def read_records(
    directory: str | Path, *, expected_report: str | None = None
) -> tuple[CaseRunRecord, ...]:
    """Read a complete campaign in plan order, checking each saved outcome.

    No solve, resume, write or URI fetch. Optional expected_report is a separately
    pinned content_fingerprint of decoded report.json. Local digests establish
    consistency, not authorship or scientific acceptance. Read trusted local
    directories only: referenced artifact files are opened to verify their bytes.
    """
    root = Path(directory)
    try:
        report = json.loads((root / "report.json").read_bytes())
        plan = json.loads((root / "plan.json").read_bytes())
        if (
            expected_report is not None
            and content_fingerprint(report) != expected_report
        ):
            raise ValueError("Campaign report differs from expected identity.")
        key = _identity(report, plan)
        records = []
        ids = set()
        indices = set()
        for spec, item in zip(plan["cases"], report["records"], strict=True):
            case = CampaignCase(**spec)
            if (
                case.case_id != case_id(plan["name"], case.parameters)
                or case.case_id in ids
                or type(case.index) is not int
                or case.index < 0
                or case.index in indices
                or type(item["reused"]) is not bool
            ):
                raise ValueError("Invalid or repeated campaign case identity.")
            path = root / "cases" / f"{case.case_id}.json"
            saved = _load_completed_record(path, case, key, archive=True)
            if (
                saved is None
                or not isfinite(saved.duration_seconds)
                or saved.duration_seconds < 0
            ):
                raise ValueError(f"Unverified campaign case: {case.case_id}")
            # Reuse may change the sample's plan index, not the physical result.
            current = replace(saved, reused=item["reused"])
            if content_fingerprint(current.summary()) != content_fingerprint(item):
                raise ValueError(f"Campaign report mismatch: {case.case_id}")
            ids.add(case.case_id)
            indices.add(case.index)
            records.append(current)
        return tuple(records)
    except (OSError, AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Cannot verify campaign at {root}: {exc}") from exc


def _identity(report, plan):
    n = len(plan["cases"])
    if (
        not n
        or report["valid"] is not True
        or report["failed"] != 0
        or report["completed"] != n
        or not report["name"]
        or any(
            obj["schema"] != CAMPAIGN_SCHEMA
            or obj["schema_version"] != CAMPAIGN_SCHEMA_VERSION
            or obj["case_count"] != n
            or obj["name"] != report["name"]
            for obj in (plan, report)
        )
    ):
        raise ValueError("Expected a complete, matching campaign plan and report.")
    science = report["scientific_inputs"]
    runtime = report["runtime"]
    identity = {"record": science["record"], "label": science["label"]}
    if (
        science["complete"] is not True
        or science["missing"]
        or science["label"] != f"campaign:{report['name']}"
        or science["fingerprint"] != content_fingerprint(identity)
        or runtime["fingerprint"] != content_fingerprint(runtime["identity"])
    ):
        raise ValueError("Incomplete or inconsistent campaign inputs or runtime.")
    return {
        "scientific_inputs": science["fingerprint"],
        "runtime": runtime["fingerprint"],
    }
