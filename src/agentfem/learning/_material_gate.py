# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Match a reviewed small-strain response without executing the material."""

from pathlib import Path

from ..provenance import content_fingerprint, read_verified_manifest
from .fields import _name
from .reviews import _scientifically_checked


def material_identity(evidence):
    spec = evidence["specification"]
    runtime = evidence["runtime"]
    provider = evidence["provider"]
    fingerprint = content_fingerprint(spec)
    if not (
        evidence["contract"] == "agentfem.learning.learned_constitutive"
        and evidence["specification_fingerprint"] == fingerprint
        and spec["kind"] == "learned_constitutive_spec"
        and spec["provider"] == provider["name"]
        and spec["kinematics"] == "small_strain"
        and {"stress", "consistent_tangent"}.issubset(spec["capabilities"])
        and runtime.get("tangent_generation")
        in {"analytic_consistent", "autodiff_consistent"}
        and runtime.get("dtype") in {"float64", "float32"}
        and spec["dtype_policy"] in {"provider_declared", runtime["dtype"]}
    ):
        raise ValueError("Inconsistent material spec, provider, precision or tangent.")
    _name(provider["version"], "provider version")
    controls = {
        k: _name(runtime.get(k), k)
        for k in (
            "framework",
            "framework_version",
            "device",
            "dtype",
            "tangent_generation",
        )
    }
    return content_fingerprint(
        {
            "specification": fingerprint,
            "provider": provider,
            "runtime": controls,
            "integration_controls": runtime.get("integration_controls"),
        }
    )


def _in_domain(counts, size):
    return (
        isinstance(counts, dict)
        and all(type(n) is int and n >= 0 for n in counts.values())
        and counts.get("in_domain") == size
        and sum(counts.values()) == size
    )


def _complete_path(solve, accepted, attempted, size):
    """Require every accepted station, not just the last batch on rank zero."""
    if not isinstance(solve, dict):
        return False
    steps, attempts = solve.get("increments"), solve.get("attempts")
    if not (
        solve.get("completed_step") is True
        and solve.get("converged") is True
        and isinstance(steps, list)
        and len(steps) == accepted
        and isinstance(attempts, list)
        and len(attempts) == attempted
        and all(type(row.get("converged")) is bool for row in attempts)
        and attempts[-1]["converged"]
        and [row for row in attempts if row["converged"]] == steps
    ):
        return False
    previous = 0.0
    for index, row in enumerate(steps, 1):
        factor = row.get("load_factor")
        if not (
            type(row.get("increment")) is int
            and row["increment"] == index
            and row.get("converged") is True
            and type(factor) in (int, float)
            and previous < factor <= 1.0
            and row.get("applicability_scope") == "global_owned"
            and _in_domain(row.get("applicability_counts"), size)
        ):
            return False
        previous = factor
    return previous == 1.0


def material_receipt(path, expected, check):
    if not callable(check):
        raise TypeError("A project-owned material evidence check is required.")
    path = Path(path).resolve(strict=True)
    try:
        record = read_verified_manifest(path, expected_seal=expected)
    except ValueError as exc:
        raise ValueError(
            "Require the independently pinned material result and artifacts."
        ) from exc
    if record.get(
        "schema"
    ) != "agentfem.simulation-result" or not _scientifically_checked(record):
        raise ValueError(
            "Require completed, scientifically verified material evidence."
        )
    try:
        evidence = record["metadata"]["learned_constitutive"]
        model = material_identity(evidence)
        spec = evidence["specification"]
        diagnostics = evidence["diagnostics"]
        counts = diagnostics["applicability_counts"]
        accepted = diagnostics["accepted_increments"]
        attempted = diagnostics["attempted_increments"]
        if not (
            type(accepted) is int
            and type(attempted) is int
            and attempted >= accepted > 0
            and counts.get("in_domain", 0) > 0
            and _in_domain(counts, counts["in_domain"])
            and _complete_path(
                record["metadata"].get("solve"),
                accepted,
                attempted,
                counts["in_domain"],
            )
        ):
            raise ValueError(
                "Require accepted increments and in-domain material points."
            )
        # A new model may use other hidden states. It cannot silently change
        # parameters, strain convention, required inputs or reference checks.
        contract = {
            k: spec[k]
            for k in (
                "kinematics",
                "tangent_convention",
                "required_inputs",
                "parameter_schema",
                "parameters",
            )
        }
        contract["kind"] = "material"
        contract["checks"] = [
            {
                k: c[k]
                for k in (
                    "kind",
                    "name",
                    "observable",
                    "reference",
                    "criterion",
                    "relative_tolerance",
                    "absolute_tolerance",
                    "validity_domain",
                )
            }
            for c in record["verification"]["claims"]
            if c["kind"] != "runtime"
        ]
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Incomplete material result.") from exc
    if check(record) is not True:
        raise ValueError("Material result rejected by project check.")
    try:
        current = read_verified_manifest(path, expected_seal=expected)
        unchanged = content_fingerprint(current) == content_fingerprint(record)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("Material evidence changed during review.") from exc
    if not unchanged:
        raise ValueError("Material evidence changed during review.")
    return model, content_fingerprint(contract)
