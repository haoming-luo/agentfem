# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""A small, solver-independent result layer.

The result layer is intentionally distinct from file writers.  XDMF, CSV, and
NumPy files are artifacts; a :class:`SimulationResult` is the scientific view
of one completed analysis and is the bridge to campaigns and datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field, field as dc_field
import json
from math import isfinite
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def _name(value: str, *, label: str = "name") -> str:
    selected = str(value).strip()
    if not selected:
        raise ValueError(f"{label} must not be empty.")
    return selected


def _finite_array(value, *, label: str) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{label} requires real values; declare real/imaginary or amplitude/phase separately.")
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain only finite values.")
    return array


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Result metadata cannot contain non-finite floats.")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        record = {}
        for key, item in value.items():
            name = str(key)
            if name in record:
                raise ValueError(f"Result metadata keys collide after JSON conversion: {name!r}.")
            record[name] = _json_value(item)
        return record
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        item = value.item()
        # Extended precision has no lossless Python scalar counterpart.
        # NumPy returns another scalar of the same type instead of narrowing.
        if isinstance(item, type(value)):
            raise ValueError(
                f"Result metadata scalar {type(value).__name__} has no lossless JSON conversion; "
                "explicitly choose a supported numeric precision or a text representation."
            )
        return _json_value(item)
    return str(value)


@dataclass(frozen=True)
class ResultQuantity:
    """One scalar or fixed-shape quantity of interest."""

    name: str
    value: object
    unit: str | None = None
    kind: str = "qoi"
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name))
        object.__setattr__(self, "kind", _name(self.kind, label="kind"))
        array = _finite_array(self.value, label=f"ResultQuantity {self.name!r}")
        if array.ndim == 0:
            object.__setattr__(self, "value", float(array))
        else:
            object.__setattr__(self, "value", array.copy())

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(np.asarray(self.value).shape)

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": _json_value(self.value),
            "unit": self.unit,
            "kind": self.kind,
            "shape": self.shape,
            "description": self.description,
        }


class _DefaultAxisUnit(str):
    """Distinguish omission from an explicit unit (including None)."""


_DEFAULT_AXIS_UNIT = _DefaultAxisUnit("s")


@dataclass(frozen=True)
class HistoryResult:
    """History with a fixed value shape. Only a time axis defaults to seconds."""

    name: str
    abscissa: object
    values: object
    unit: str | None = None
    abscissa_name: str = "time"
    abscissa_unit: str | None = _DEFAULT_AXIS_UNIT
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name))
        object.__setattr__(
            self,
            "abscissa_name",
            _name(self.abscissa_name, label="abscissa_name"),
        )
        if self.abscissa_unit is _DEFAULT_AXIS_UNIT:
            object.__setattr__(self, "abscissa_unit", "s" if self.abscissa_name == "time" else None)
        x = _finite_array(self.abscissa, label=f"HistoryResult {self.name!r} abscissa")
        y = _finite_array(self.values, label=f"HistoryResult {self.name!r} values")
        if x.ndim != 1:
            raise ValueError("HistoryResult.abscissa must be one-dimensional.")
        if y.ndim == 0 or y.shape[0] != x.size:
            raise ValueError(
                "HistoryResult.values first dimension must match abscissa length."
            )
        if x.size > 1 and np.any(np.diff(x) <= 0.0):
            raise ValueError("HistoryResult.abscissa must be strictly increasing.")
        object.__setattr__(self, "abscissa", x.copy())
        object.__setattr__(self, "values", y.copy())

    @property
    def value_shape(self) -> tuple[int, ...]:
        return tuple(self.values.shape[1:])

    @property
    def latest(self):
        if self.values.shape[0] == 0:
            raise ValueError(f"HistoryResult {self.name!r} is empty.")
        value = self.values[-1]
        return float(value) if np.asarray(value).ndim == 0 else value.copy()

    def as_dict(self, *, include_values: bool = True) -> dict[str, object]:
        record = {
            "name": self.name,
            "unit": self.unit,
            "abscissa_name": self.abscissa_name,
            "abscissa_unit": self.abscissa_unit,
            "sample_count": int(self.abscissa.size),
            "abscissa_range": None if not self.abscissa.size else [float(self.abscissa[0]), float(self.abscissa[-1])],
            "value_shape": self.value_shape,
            "description": self.description,
        }
        if include_values:
            record["abscissa"] = self.abscissa.tolist()
            record["values"] = self.values.tolist()
        return record


@dataclass(frozen=True)
class FieldResult:
    """A named live field or an external field artifact."""

    name: str
    field: object | None = None
    unit: str | None = None
    location: str = "nodes"
    artifact: str | Path | None = None
    description: str = ""
    processing: Mapping[str, object] = dc_field(default_factory=dict)
    sampling: object | None = dc_field(default=None, repr=False, compare=False)
    artifact_value_shape: tuple[int,...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name))
        object.__setattr__(self, "processing", dict(self.processing))
        if self.field is None and self.artifact is None:
            raise ValueError("FieldResult requires a live field or artifact.")

    def as_dict(self) -> dict[str, object]:
        value_shape = getattr(self.field, "ufl_shape", None)
        if value_shape is None and hasattr(self.field, "value"):
            value_shape = getattr(self.field.value, "ufl_shape", None)
        if value_shape is None:
            value_shape = self.artifact_value_shape
        return {
            "name": self.name,
            "unit": self.unit,
            "location": self.location,
            "value_shape": None if value_shape is None else tuple(value_shape),
            "live": self.field is not None,
            "artifact": None if self.artifact is None else str(self.artifact),
            "description": self.description,
            "processing": _json_value(self.processing),
        }


@dataclass(frozen=True)
class CheckpointRecord:
    """One restart asset with an explicit portability boundary."""

    name: str
    path: str | Path
    schema: str
    step_name: str
    coordinate_name: str
    coordinate_value: float
    portable: bool = False
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name))
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "schema", _name(self.schema, label="schema"))
        object.__setattr__(self, "step_name", _name(self.step_name, label="step_name"))
        object.__setattr__(
            self,
            "coordinate_name",
            _name(self.coordinate_name, label="coordinate_name"),
        )
        value = float(self.coordinate_value)
        if not isfinite(value):
            raise ValueError("Checkpoint coordinate_value must be finite.")
        object.__setattr__(self, "coordinate_value", value)

    def as_dict(self, *, artifact_base: str | Path | None = None) -> dict[str, object]:
        selected_path = str(self.path)
        if artifact_base is not None:
            selected_path = _portable_artifact_path(
                self.path,
                Path(artifact_base).resolve(),
            )
        return {
            "name": self.name,
            "path": selected_path,
            "schema": self.schema,
            "step_name": self.step_name,
            "coordinate_name": self.coordinate_name,
            "coordinate_value": self.coordinate_value,
            "portable": bool(self.portable),
            "metadata": _json_value(self.metadata),
        }

    def write_manifest(self, path: str | Path | None = None) -> Path:
        from .._atomic_text import atomic_write_text

        output = (
            self.path.with_suffix(self.path.suffix + ".checkpoint.json")
            if path is None
            else Path(path)
        )
        atomic_write_text(
            output,
            json.dumps(
                self.as_dict(artifact_base=output.parent),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
        )
        return output


@dataclass
class SimulationResult:
    """Scientific results and artifacts from one simulation."""

    name: str
    status: str = "completed"
    quantities: dict[str, ResultQuantity] = field(default_factory=dict)
    fields: dict[str, FieldResult] = field(default_factory=dict)
    histories: dict[str, HistoryResult] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    checkpoints: dict[str, CheckpointRecord] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    verification: object | None = None
    scientific_inputs: dict[str, object] = field(default_factory=dict)
    # Append new public fields so existing positional construction remains
    # backward compatible.  New code should still prefer keyword arguments.
    performance: dict[str, object] = field(default_factory=dict)
    checkpoint_contract: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = _name(self.name)
        self.status = _name(self.status, label="status")
        self._required_artifacts: dict[str, Path] = {}

    def add_quantity(
        self,
        name: str,
        value,
        *,
        unit: str | None = None,
        kind: str = "qoi",
        description: str = "",
    ) -> ResultQuantity:
        quantity = ResultQuantity(name, value, unit, kind, description)
        self.quantities[quantity.name] = quantity
        return quantity

    def add_quantities(
        self,
        values: Mapping[str, object],
        *,
        units: Mapping[str, str | None] | None = None,
        kind: str = "qoi",
        descriptions: Mapping[str, str] | None = None,
    ) -> dict[str, ResultQuantity]:
        """Record a named quantity mapping without repetitive calls."""

        selected_units = units or {}
        selected_descriptions = descriptions or {}
        return {
            name: self.add_quantity(
                name,
                value,
                unit=selected_units.get(name),
                kind=kind,
                description=selected_descriptions.get(name, ""),
            )
            for name, value in values.items()
        }

    def add_field(
        self,
        name: str,
        value=None,
        *,
        unit: str | None = None,
        location: str = "nodes",
        artifact: str | Path | None = None,
        description: str = "",
        processing: Mapping[str, object] | None = None,
        sampling=None,
        artifact_value_shape=None,
    ) -> FieldResult:
        item = FieldResult(
            name,
            value,
            unit,
            location,
            artifact,
            description,
            {} if processing is None else processing,
            sampling,
            artifact_value_shape,
        )
        self.fields[item.name] = item
        return item

    def add_history(
        self,
        name: str,
        abscissa,
        values,
        *,
        unit: str | None = None,
        abscissa_name: str = "time",
        abscissa_unit: str | None = _DEFAULT_AXIS_UNIT,
        description: str = "",
    ) -> HistoryResult:
        item = HistoryResult(
            name,
            abscissa,
            values,
            unit,
            abscissa_name,
            abscissa_unit,
            description,
        )
        self.histories[item.name] = item
        return item

    def add_histories(
        self,
        abscissa,
        values: Mapping[str, object],
        *,
        units: Mapping[str, str | None] | None = None,
        abscissa_name: str = "time",
        abscissa_unit: str | None = _DEFAULT_AXIS_UNIT,
        descriptions: Mapping[str, str] | None = None,
    ) -> dict[str, HistoryResult]:
        """Record histories sharing one time, load, or frequency axis."""

        selected_units = units or {}
        selected_descriptions = descriptions or {}
        return {
            name: self.add_history(
                name,
                abscissa,
                history_values,
                unit=selected_units.get(name),
                abscissa_name=abscissa_name,
                abscissa_unit=abscissa_unit,
                description=selected_descriptions.get(name, ""),
            )
            for name, history_values in values.items()
        }

    def add_artifact(self, name: str, path: str | Path, *, required: bool = False) -> Path:
        """Register a path. Required exports must be present and keep their key.

        For collective publication, finish writing first and register the
        same shared file on every rank. Required paths refer to actual files
        at registration. Optional relative paths remain manifest-relative.
        """
        name = _name(name)
        selected = Path(path)
        if required or name in self._required_artifacts:
            existing = self._required_artifacts.get(name, self.artifacts.get(name))
            if existing is not None and Path(existing).resolve() != selected.resolve():
                raise ValueError(f"AFM-ARTIFACT: {name!r} already names {existing}, not {selected}.")
            if not selected.is_file():
                raise ValueError(f"AFM-ARTIFACT: missing file for {name!r}: {selected}.")
            # Keep the link itself so a later retarget still fails the check.
            self._required_artifacts[name] = selected.resolve()
            self.artifacts[name] = selected.absolute()
        else:
            self.artifacts[name] = selected
        return selected

    def add_table(self, name: str, path: str | Path, values, *, columns, required=False) -> Path:
        """Write and register one finite numeric CSV, in the supplied column order.

        For single-writer reports, not rank-local partitions or large field
        storage. Use add_artifact after a collective writer for distributed data.
        """
        from io import StringIO
        from .._atomic_text import atomic_write_text

        name = _name(name)
        target = Path(path)
        if name in self.artifacts or any(
            target.resolve() == Path(p).resolve() for p in self.artifacts.values()
        ):
            raise ValueError(f"AFM-ARTIFACT: duplicate table key or path: {name!r}.")
        labels = tuple(columns.split(",") if isinstance(columns, str) else columns)
        if (not labels or any(not isinstance(x, str) or not x.strip()
                              or any(c in x for c in ',\"\r\n') for x in labels)
                or len({x.strip() for x in labels}) != len(labels)):
            raise ValueError("Supply distinct, nonempty CSV column labels.")
        if np.ma.is_masked(values):
            raise ValueError("Select common, unmasked table rows first.")
        rows = _finite_array(values, label=name)
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != len(labels):
            raise ValueError("Expected a nonempty matrix with one column per label.")
        stream = StringIO()
        np.savetxt(stream, rows, delimiter=",", header=",".join(labels), comments="")
        atomic_write_text(target, stream.getvalue())
        # Even an optional table was written relative to the working directory.
        self.add_artifact(name, target.absolute(), required=required)
        return target

    def add_checkpoint(self, checkpoint: CheckpointRecord) -> CheckpointRecord:
        """Register restart state without confusing it with a result field."""

        self.checkpoints[checkpoint.name] = checkpoint
        self.add_artifact(f"checkpoint_{checkpoint.name}", checkpoint.path)
        return checkpoint

    def add_checkpoint_contract(self, contract) -> dict[str, object]:
        """Attach the preflighted durable-state contract used by the Step."""

        if not isinstance(contract, Mapping):
            raise TypeError("checkpoint contract must be a mapping.")
        selected = _json_value(dict(contract))
        if selected.get("schema") != "agentfem.checkpoint-contract":
            raise ValueError(
                "Checkpoint contract must use schema "
                "'agentfem.checkpoint-contract'."
            )
        if selected.get("status") not in {
            "accepted",
            "available_not_requested",
        }:
            raise ValueError("Checkpoint contract has an invalid preflight status.")
        capabilities = selected.get("capabilities")
        if not isinstance(capabilities, Mapping) or capabilities.get("kind") != (
            "checkpoint_capabilities"
        ):
            raise ValueError(
                "Checkpoint contract requires typed checkpoint capabilities."
            )
        policy = selected.get("policy")
        if policy is not None and (
            not isinstance(policy, Mapping)
            or policy.get("kind") != "checkpoint_policy"
        ):
            raise ValueError("Checkpoint contract policy is not typed.")
        self.checkpoint_contract = selected
        return self.checkpoint_contract

    def add_scientific_inputs(
        self,
        values: Mapping[str, object] | None = None,
        **named: object,
    ) -> dict[str, object]:
        """Attach inputs whose content identity should travel with this result.

        File inputs are hashed by content, arrays by dtype/shape/bytes, and
        scientific objects through ``to_ir()``, ``as_dict()``, or ``summary()``.
        Objects without one of these contracts remain visible as incomplete
        coverage instead of receiving a misleading fingerprint.
        """

        selected = {} if values is None else dict(values)
        overlap = set(selected).intersection(named)
        if overlap:
            raise ValueError(
                "Scientific input names must be unique; duplicated "
                f"{tuple(sorted(overlap))}."
            )
        selected.update(named)
        self.scientific_inputs.update(selected)
        return self.scientific_input_manifest()

    def scientific_input_manifest(self) -> dict[str, object]:
        """Return the current content-addressed scientific input record."""

        from ..provenance import scientific_input_manifest

        return scientific_input_manifest(
            self.scientific_inputs,
            label=f"result:{self.name}",
            require_nonempty=True,
        )

    def add_verification(self, report, *, replace: bool = False):
        """Accumulate verification evidence without changing solver status.

        Use replace=True only to intentionally discard the previous assessment.
        Conflicting claims with the same name are rejected before mutation.

        ``status='completed'`` describes execution.  The verification report
        separately distinguishes computed, converged, verified, and validated
        results so a successful solver call cannot silently imply scientific
        acceptance.
        """

        from ..verification import VerificationReport

        if not isinstance(report, VerificationReport):
            raise TypeError("add_verification requires a VerificationReport.")
        previous = self.verification
        if previous is not None and not replace:
            from dataclasses import replace as updated
            from ..verification import _unique_claims

            if previous.scope != report.scope or (
                previous.quality_policy and report.quality_policy
                and previous.quality_policy != report.quality_policy
            ):
                raise ValueError("Incompatible verification scopes or policies; use replace=True explicitly.")
            from ..verification import trust_rank
            levels = (previous.minimum_trust_level, report.minimum_trust_level)
            report = updated(
                report, claims=_unique_claims((*previous.claims, *report.claims)),
                computed=previous.computed and report.computed,
                converged=previous.converged and report.converged,
                quality_policy=previous.quality_policy or report.quality_policy,
                minimum_trust_level=max(filter(None, levels), key=trust_rank, default=None),
            )
        self.verification = report
        return report

    def check_quantity(self, observable: str, *, expected, reference: str, name=None,
                       absolute_tolerance=0., relative_tolerance=0., strict=False):
        """Compare an existing named quantity, retaining earlier verification.

        Use a direct VerificationClaim for other samples, validity domains
        or additional evidence. A failed comparison does not fail the solve.
        """
        from ..verification import VerificationClaim, report

        claim = VerificationClaim.compare(
            name=observable if name is None else name, observable=observable,
            actual=self.quantity(observable), expected=expected, reference=reference,
            absolute_tolerance=absolute_tolerance, relative_tolerance=relative_tolerance,
            strict=strict,
        )
        self.add_verification(report(claim))
        return claim

    def add_performance(self, evidence):
        """Attach portable execution-cost evidence without changing trust."""

        from .performance import PerformanceEvidence

        if isinstance(evidence, PerformanceEvidence):
            record = evidence.as_dict()
        elif isinstance(evidence, Mapping):
            record = dict(evidence)
        else:
            raise TypeError(
                "add_performance requires PerformanceEvidence or a mapping."
            )
        if record.get("schema") != "agentfem.performance-evidence":
            raise ValueError(
                "Performance evidence must use schema "
                "'agentfem.performance-evidence'."
            )
        self.performance = _json_value(record)
        return self.performance

    def verify(
        self,
        quality="engineering",
        *,
        claims=(),
        converged: bool | None = None,
        required_quantities=(),
        required_histories=(),
        required_artifacts=(),
    ):
        """Apply a named quality preset and attach its evidence report.

        The default engineering preset runs deterministic payload checks and
        requires solver-convergence evidence. The release preset additionally
        requires an explicit scientific verification claim.
        """

        from ..verification import assess

        return assess(
            self,
            quality,
            claims=claims,
            converged=converged,
            required_quantities=required_quantities,
            required_histories=required_histories,
            required_artifacts=required_artifacts,
        )

    @property
    def trust_level(self) -> str:
        if self.verification is not None:
            return self.verification.trust_level
        return "computed" if self.status == "completed" else "not_computed"

    def add_dof_statistics(
        self,
        field,
        *,
        prefix: str | None = None,
        unit: str | None = None,
    ) -> dict[str, float | int]:
        """Record global coefficient statistics as scalar dataset-ready QoIs.

        These are interpolation-coefficient statistics, not domain integrals.
        Use :mod:`agentfem.results.quantities` for physical integrals/averages.
        """

        selected_name = prefix or getattr(
            getattr(field, "value", field),
            "name",
            "field",
        )
        statistics = dof_statistics(field)
        for statistic, value in statistics.items():
            self.add_quantity(
                f"{selected_name}_{statistic}",
                value,
                unit=None if statistic == "dof_count" else unit,
                kind="dof_statistic",
            )
        return statistics

    def quantity(self, name: str):
        try:
            return self.quantities[name].value
        except KeyError as exc:
            raise KeyError(
                f"Unknown result quantity {name!r}. "
                f"Available: {tuple(self.quantities)}."
            ) from exc

    def field(self, name: str):
        try:
            return self.fields[name].field
        except KeyError as exc:
            raise KeyError(
                f"Unknown result field {name!r}. Available: {tuple(self.fields)}."
            ) from exc

    def outputs(self, names: Iterable[str] | None = None) -> dict[str, object]:
        selected = tuple(self.quantities) if names is None else tuple(names)
        return {name: self.quantity(name) for name in selected}

    def to_sample(
        self,
        *,
        case_id: str,
        inputs: Mapping[str, object],
        outputs: Iterable[str] | None = None,
        provenance: Mapping[str, object] | None = None,
    ):
        """Create a dataset sample without copying live finite-element fields."""

        from agentfem.datasets import Sample
        from agentfem.provenance import ORIGIN

        evidence = {
            "software_origin": dict(ORIGIN),
            "simulation_result": self.summary(),
            **({} if provenance is None else dict(provenance)),
        }
        return Sample(
            case_id=case_id,
            inputs=dict(inputs),
            outputs=self.outputs(outputs),
            provenance=evidence,
            artifacts={
                name: str(path) for name, path in self.artifacts.items()
            },
        )

    def summary(self) -> dict[str, object]:
        return {
            "kind": "simulation_result",
            "name": self.name,
            "status": self.status,
            "trust_level": self.trust_level,
            "quantities": tuple(self.quantities),
            "fields": tuple(self.fields),
            "histories": tuple(self.histories),
            "artifacts": {key: str(value) for key, value in self.artifacts.items()},
            "checkpoints": tuple(self.checkpoints),
            "checkpoint_contract": _json_value(self.checkpoint_contract),
            "metadata": _json_value(self.metadata),
            "performance": _json_value(self.performance),
            "scientific_inputs": self.scientific_input_manifest(),
            "verification": (
                None
                if self.verification is None
                else self.verification.as_dict()
            ),
        }

    def format(self) -> str:
        """Return a concise human-facing completion summary.

        Full numeric records remain available through ``manifest()`` and
        ``write_manifest()``; they are intentionally not dumped to a terminal.
        """

        lines = [
            f"Result: {self.name}",
            f"  status: {self.status}",
            f"  trust: {self.trust_level}",
            f"  quantities: {len(self.quantities)}",
            f"  fields: {len(self.fields)}",
            f"  histories: {len(self.histories)}",
            f"  artifacts: {len(self.artifacts)}",
        ]
        if self.verification is not None and self.verification.quality_policy:
            lines.insert(
                3,
                f"  quality: {self.verification.quality_policy} "
                f"({'accepted' if self.verification.acceptable else 'not accepted'})",
            )
        if "field_run" in self.metadata:
            from .._result_menu import field_run_brief, format_field_run

            lines.extend("  " + row for row in format_field_run(field_run_brief(self.metadata)))
        wall_seconds = self.performance.get("wall_seconds")
        if wall_seconds is not None:
            lines.insert(3, f"  wall time: {float(wall_seconds):.6g} s")
        if self.artifacts:
            lines.append(
                "  files: " + ", ".join(sorted(self.artifacts))
            )
        if self.checkpoint_contract:
            scope = self.checkpoint_contract["capabilities"]["payload_scope"]
            status = self.checkpoint_contract["status"]
            lines.append(f"  checkpoint: {scope} ({status})")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()

    def manifest(
        self,
        *,
        include_histories: bool = False,
        artifact_base: str | Path | None = None,
    ) -> dict[str, object]:
        record = {
            "schema": "agentfem.simulation-result",
            "schema_version": "0.1.0",
            **self.summary(),
            "quantity_records": [
                item.as_dict() for item in self.quantities.values()
            ],
            "field_records": [item.as_dict() for item in self.fields.values()],
            "history_records": [
                item.as_dict(include_values=include_histories)
                for item in self.histories.values()
            ],
            "checkpoint_records": [
                item.as_dict(artifact_base=artifact_base)
                for item in self.checkpoints.values()
            ],
        }
        if artifact_base is not None:
            base = Path(artifact_base).resolve()
            record["artifacts"] = {
                name: _portable_artifact_path(path, base)
                for name, path in self.artifacts.items()
            }
            for item in record["field_records"]:
                if item.get("artifact") and Path(item["artifact"]).is_absolute():
                    item["artifact"] = _portable_artifact_path(item["artifact"], base)
        return record

    def collective_manifest(
        self,
        comm,
        *,
        include_histories: bool = False,
        artifact_base: str | Path | None = None,
    ) -> dict[str, object]:
        """Return one rank-consistent complete result record.

        Every rank first constructs its own record so rank-local quantities,
        metadata, field descriptions, or artifact names cannot be silently
        published as a global MPI result.  Equivalent records retain rank
        zero's canonical copy on every rank.
        """

        record = None
        local_error = None
        try:
            record = self.manifest(
                include_histories=include_histories,
                artifact_base=artifact_base,
            )
        except Exception as exc:  # pragma: no cover - exercised under MPI
            local_error = f"{type(exc).__name__}: {exc}"
        errors = comm.allgather(local_error)
        failures = [
            f"rank {rank}: {error}"
            for rank, error in enumerate(errors)
            if error is not None
        ]
        if failures:
            raise RuntimeError(
                "SimulationResult manifest construction failed collectively; "
                + "; ".join(failures)
            )
        from ..provenance import collective_canonical_record

        return collective_canonical_record(
            record,
            comm=comm,
            label="SimulationResult manifest",
        )

    def write_manifest(
        self,
        path: str | Path,
        *,
        include_histories: bool = False,
        relative_artifacts: bool = True,
        comm=None,
        history_storage: str = "inline",
    ) -> Path:
        """Publish a sealed result; optionally store complete histories in NPZ.

        ``history_storage='npz'`` requires ``include_histories=True``. It stores
        binary64 curves and shared axes without resampling, then atomically
        publishes their JSON references. Existing inline defaults are unchanged.
        All MPI ranks must supply the same complete scientific histories.
        """
        output = Path(path)
        if comm is not None:
            publication_contracts = tuple(
                comm.allgather(
                    (
                        str(output.expanduser().resolve()),
                        bool(include_histories),
                        bool(relative_artifacts),
                        str(history_storage),
                        tuple(sorted(self._required_artifacts.items())),
                    )
                )
            )
            if any(
                value != publication_contracts[0]
                for value in publication_contracts[1:]
            ):
                raise RuntimeError(
                    "SimulationResult manifest publication contract differs "
                    f"across MPI ranks: {publication_contracts}."
                )
        if history_storage not in ("inline", "npz"):
            raise ValueError("history_storage must be 'inline' or 'npz'.")
        if history_storage == "npz" and not include_histories:
            raise ValueError("NPZ history storage requires include_histories=True.")
        archive_records = archive_arrays = None
        if history_storage == "npz":
            from .history_archive import _prepare
            from ..provenance import collective_call, collective_canonical_record

            def prepare_histories():
                if "history_archive" in self.artifacts:
                    raise ValueError("Artifact name 'history_archive' is reserved for NPZ histories.")
                return _prepare(self.histories.values())

            if comm is None:
                archive_records, archive_arrays = prepare_histories()
            else:
                archive_records, archive_arrays = collective_call(
                    prepare_histories, comm=comm, label="History archive preparation",
                )
                # Array keys bind shape and every binary64 bit. Metadata-only
                # agreement is insufficient: different rank values must fail.
                collective_canonical_record(
                    archive_records, comm=comm, label="History archive data",
                )
        artifact_base = output.parent if relative_artifacts else None
        if comm is None:
            record = self.manifest(
                include_histories=include_histories and history_storage == "inline",
                artifact_base=artifact_base,
            )
        else:
            record = self.collective_manifest(
                comm,
                include_histories=include_histories and history_storage == "inline",
                artifact_base=artifact_base,
            )
        from .. import __version__
        from .._atomic_text import atomic_write_text
        from ..provenance import runtime_manifest, seal_manifest

        write_error = None
        if comm is None or comm.rank == 0:
            try:
                for key, expected in self._required_artifacts.items():
                    actual = self.artifacts.get(key)
                    if (actual is None or Path(actual).resolve() != expected
                            or not expected.is_file() or expected == output.resolve()):
                        raise ValueError(f"AFM-ARTIFACT: missing or replaced {key!r}: {expected}.")
                output.parent.mkdir(parents=True, exist_ok=True)
                if archive_records is not None:
                    from .history_archive import _publish

                    record["history_archive"] = _publish(output, archive_records, archive_arrays)
                    record["history_records"] = archive_records
                    archive_path = output.parent / record["history_archive"]["artifact"]
                    record["artifacts"]["history_archive"] = (
                        archive_path.name if relative_artifacts else str(archive_path.resolve())
                    )
                # The manifest is protected by manifest_sha256, not by a
                # recursive hash of its own missing/previous file bytes.
                # Preserve the live result's output locator; omit only paths
                # resolving to this publication from the serialized inventory.
                for name, value in tuple(record["artifacts"].items()):
                    artifact = Path(value).expanduser()
                    if not artifact.is_absolute():
                        artifact = output.parent / artifact
                    resolved = artifact.resolve()
                    if name in self._required_artifacts and resolved != self._required_artifacts[name]:
                        raise ValueError(f"AFM-ARTIFACT: manifest points to a different file for {name!r}.")
                    if resolved == output.resolve():
                        del record["artifacts"][name]
                record["runtime"] = runtime_manifest()
                record["provenance_seal"] = seal_manifest(
                    record,
                    base=output.parent,
                    producer_version=__version__,
                )
                atomic_write_text(
                    output,
                    json.dumps(
                        record,
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n",
                )
            except Exception as exc:
                write_error = f"{type(exc).__name__}: {exc}"
        if comm is not None:
            write_error = comm.bcast(write_error, root=0)
        if write_error is not None:
            raise RuntimeError(
                "SimulationResult manifest publication failed on rank 0: "
                f"{write_error}"
            )
        return output


def _portable_artifact_path(path: str | Path, base: Path) -> str:
    selected = Path(path)
    resolved = selected.resolve() if selected.is_absolute() else (base / selected).resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        return str(selected)


def from_solution(
    solution,
    *,
    name: str = "result",
    field_name: str | None = None,
    unit: str | None = None,
    metadata: Mapping[str, object] | None = None,
    scientific_inputs: Mapping[str, object] | None = None,
) -> SimulationResult:
    """Wrap one solved field in a :class:`SimulationResult`."""

    result = SimulationResult(
        name=name,
        metadata={} if metadata is None else dict(metadata),
        scientific_inputs=(
            {} if scientific_inputs is None else dict(scientific_inputs)
        ),
    )
    selected_name = field_name or getattr(solution, "name", "solution")
    result.add_field(
        selected_name,
        solution,
        unit=unit,
        processing={
            "method": "primary_finite_element_solution",
            "representation": "finite_element_dofs",
            "postprocessed": False,
        },
    )
    return result


def dof_statistics(field) -> dict[str, float | int]:
    """Return global finite dof statistics for a DOLFINx-like field.

    These are coefficient statistics, not physical domain integrals.  Ghost
    entries are excluded when the function-space index map is available.
    """

    selected = getattr(field, "value", field)
    values = np.asarray(selected.x.array)
    space = selected.function_space
    index_map = getattr(space.dofmap, "index_map", None)
    block_size = int(getattr(space.dofmap, "index_map_bs", 1))
    if index_map is not None:
        values = values[: int(index_map.size_local) * block_size]
    if values.size == 0:
        local_min = np.inf
        local_max = -np.inf
        local_abs = 0.0
    else:
        local_min = float(np.min(values))
        local_max = float(np.max(values))
        local_abs = float(np.max(np.abs(values)))
    comm = getattr(space.mesh, "comm", None)
    if comm is None:
        global_min, global_max, global_abs, global_count = (
            local_min,
            local_max,
            local_abs,
            int(values.size),
        )
    else:
        from mpi4py import MPI

        global_min = comm.allreduce(local_min, op=MPI.MIN)
        global_max = comm.allreduce(local_max, op=MPI.MAX)
        global_abs = comm.allreduce(local_abs, op=MPI.MAX)
        global_count = comm.allreduce(int(values.size), op=MPI.SUM)
    return {
        "minimum": float(global_min),
        "maximum": float(global_max),
        "max_abs": float(global_abs),
        "dof_count": int(global_count),
    }
