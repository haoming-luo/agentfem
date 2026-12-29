# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Restart envelopes shared by transient finite-element procedures.

Fast rank-local shards remain the default. Schema v5 can additionally store
an explicit coordinate-keyed nodal state for restart across MPI partitions and
rank counts, binds coordinate- and solution-element semantics, and requires an
explicit identity for every time-dependent input;
constitutive integration-point state is not implied by that portable nodal
contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import operator
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
from mpi4py import MPI

from . import fields
from ._checkpoint_payloads import validate_file as _validate_checkpoint_file


TRANSIENT_CHECKPOINT_SCHEMA = "agentfem.transient-checkpoint.v5"
_TRANSIENT_ARRAY_CHECKPOINT_SCHEMA = "agentfem.transient-checkpoint.v6"
_TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA = "agentfem.transient-checkpoint.v7"
HARMONIC_SWEEP_CHECKPOINT_SCHEMA = "agentfem.harmonic-sweep-checkpoint.v2"
_LEGACY_TRANSIENT_CHECKPOINT_SCHEMAS = {
    "agentfem.transient-checkpoint.v1",
    "agentfem.transient-checkpoint.v2",
    "agentfem.transient-checkpoint.v3",
}
_ELEMENT_BOUND_TRANSIENT_CHECKPOINT_SCHEMA = "agentfem.transient-checkpoint.v4"


_CHECKPOINT_BOUNDARIES = {
    "accepted_step",
    "accepted_increment",
    "accepted_frequency_point",
    "accepted_cycle",
    "manual_state",
}
_CHECKPOINT_PAYLOAD_SCOPES = {
    "full_restart_state",
    "field_state",
    "progress_ledger",
}
_RANK_COUNT_PORTABILITY = {
    "supported",
    "requires_portable_policy",
    "unsupported",
}


@dataclass(frozen=True)
class CheckpointCapabilities:
    """Executable contract for one procedure's durable restart boundary.

    ``payload_scope`` deliberately answers a different question from
    ``rank_count_portability``.  A scalar sweep ledger can be portable without
    being a full solution restart, while a complete field checkpoint can be
    valid only for the original partition.  Keeping those claims separate
    prevents a generic ``portable=True`` label from overstating what is saved.
    """

    schemas: tuple[str, ...]
    boundary: str
    payload_scope: str
    state_components: tuple[str, ...]
    atomic_publication: bool
    rank_count_portability: str
    identity_scope: tuple[str, ...]
    limitations: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        schemas = tuple(str(item).strip() for item in self.schemas)
        if not schemas or any(not item for item in schemas):
            raise ValueError("Checkpoint capabilities require non-empty schemas.")
        object.__setattr__(self, "schemas", schemas)
        if self.boundary not in _CHECKPOINT_BOUNDARIES:
            raise ValueError(f"Unsupported checkpoint boundary {self.boundary!r}.")
        if self.payload_scope not in _CHECKPOINT_PAYLOAD_SCOPES:
            raise ValueError(
                f"Unsupported checkpoint payload scope {self.payload_scope!r}."
            )
        if self.rank_count_portability not in _RANK_COUNT_PORTABILITY:
            raise ValueError(
                "Unsupported checkpoint rank-count portability "
                f"{self.rank_count_portability!r}."
            )
        for name in (
            "state_components",
            "identity_scope",
            "limitations",
            "evidence",
        ):
            values = tuple(str(item).strip() for item in getattr(self, name))
            if any(not item for item in values):
                raise ValueError(f"Checkpoint capability {name} cannot contain blanks.")
            object.__setattr__(self, name, values)
        if not self.state_components:
            raise ValueError("Checkpoint capabilities require explicit state components.")
        if not self.identity_scope:
            raise ValueError("Checkpoint capabilities require an identity scope.")

    @property
    def full_restart(self) -> bool:
        """Whether the payload claims the complete durable procedure state."""

        return self.payload_scope == "full_restart_state"

    def validate_policy(self, policy: "CheckpointPolicy") -> None:
        """Reject a requested cross-rank contract that this procedure cannot meet."""

        if not isinstance(policy, CheckpointPolicy):
            raise TypeError("policy must be a CheckpointPolicy.")
        if policy.portable and self.rank_count_portability == "unsupported":
            raise ValueError(
                "This procedure's checkpoint is bound to the original MPI rank "
                "count and partition; portable=True is not supported."
            )

    def effective_rank_count_portability(
        self,
        policy: "CheckpointPolicy | None" = None,
    ) -> bool | None:
        """Return the effective cross-rank claim under *policy*."""

        if self.rank_count_portability == "supported":
            return True
        if self.rank_count_portability == "unsupported":
            return False
        if policy is None:
            return None
        return bool(policy.portable)

    def summary(
        self,
        *,
        policy: "CheckpointPolicy | None" = None,
    ) -> dict[str, object]:
        if policy is not None:
            self.validate_policy(policy)
        return {
            "kind": "checkpoint_capabilities",
            "schemas": self.schemas,
            "boundary": self.boundary,
            "payload_scope": self.payload_scope,
            "full_restart": self.full_restart,
            "state_components": self.state_components,
            "atomic_publication": bool(self.atomic_publication),
            "rank_count_portability": self.rank_count_portability,
            "effective_rank_count_portable": (
                self.effective_rank_count_portability(policy)
            ),
            "identity_scope": self.identity_scope,
            "limitations": self.limitations,
            "evidence": self.evidence,
        }


def capabilities_of(procedure) -> CheckpointCapabilities:
    """Return an explicitly declared checkpoint contract, never an inference."""

    declaration = getattr(procedure, "checkpoint_capabilities", None)
    if not callable(declaration):
        raise TypeError(
            f"{type(procedure).__name__} does not declare checkpoint capabilities."
        )
    capabilities = declaration()
    if not isinstance(capabilities, CheckpointCapabilities):
        raise TypeError(
            f"{type(procedure).__name__}.checkpoint_capabilities() must return "
            "CheckpointCapabilities."
        )
    return capabilities


def validate_policy(procedure, policy: "CheckpointPolicy") -> CheckpointCapabilities:
    """Validate a checkpoint policy before a procedure starts advancing."""

    capabilities = capabilities_of(procedure)
    capabilities.validate_policy(policy)
    return capabilities


def preflight_contract(
    procedure,
    policy: "CheckpointPolicy | None" = None,
) -> dict[str, object] | None:
    """Resolve one truthful checkpoint contract before numerical execution.

    A procedure that does not implement durable restart simply returns no
    contract when checkpointing was not requested.  Once a policy is
    requested, however, a missing or incompatible declaration is a structured
    model-preflight error rather than a late solver failure.
    """

    validate_policy_argument(policy)
    declaration = getattr(procedure, "checkpoint_capabilities", None)
    if not callable(declaration):
        if policy is None:
            return None
        _raise_preflight_error(
            code="AFM-CHECKPOINT-001",
            message=(
                f"{type(procedure).__name__} does not declare a durable "
                "checkpoint capability."
            ),
            hint=(
                "Remove checkpoint= or choose a procedure that explicitly "
                "declares its accepted restart boundary."
            ),
        )
    capabilities = capabilities_of(procedure)
    try:
        if policy is not None:
            capabilities.validate_policy(policy)
    except (TypeError, ValueError) as exc:
        _raise_preflight_error(
            code="AFM-CHECKPOINT-003",
            message=str(exc),
            hint=(
                "Choose a checkpoint policy supported by this procedure or "
                "disable the unsupported portability request."
            ),
            capabilities=capabilities.summary(),
        )
    return {
        "schema": "agentfem.checkpoint-contract",
        "schema_version": "0.1.0",
        "status": "accepted" if policy is not None else "available_not_requested",
        "policy": None if policy is None else policy.summary(),
        "capabilities": capabilities.summary(policy=policy),
    }


def validate_policy_argument(policy: "CheckpointPolicy | None") -> None:
    """Validate the public checkpoint keyword before a provider is lowered."""

    if policy is not None and not isinstance(policy, CheckpointPolicy):
        _raise_preflight_error(
            code="AFM-CHECKPOINT-002",
            message="checkpoint= must be created with checkpointing.every(...).",
            hint="Use agentfem.checkpointing.every(...) for automatic checkpoints.",
        )


def _raise_preflight_error(
    *,
    code: str,
    message: str,
    hint: str,
    **context,
) -> None:
    from .validation import ModelValidationError, ValidationReport, issue

    raise ModelValidationError(
        ValidationReport.from_issues(
            (
                issue(
                    code,
                    "model.step.checkpoint",
                    message,
                    hint=hint,
                    **context,
                ),
            ),
            scope="checkpoint_preflight",
        )
    )


@dataclass(frozen=True)
class CheckpointPolicy:
    """Automatic checkpoint cadence at accepted procedure boundaries."""

    every: int
    directory: Path
    final: bool = True
    prefix: str | None = None
    keep_last: int | None = None
    portable: bool = False

    def __post_init__(self) -> None:
        interval = _checkpoint_count(self.every, "every")
        object.__setattr__(self, "every", interval)
        object.__setattr__(self, "directory", Path(self.directory))
        if self.prefix is not None and (
            not isinstance(self.prefix, str)
            or not self.prefix.strip()
            or self.prefix in {".", ".."}
            or "/" in self.prefix
            or "\\" in self.prefix
            or "\x00" in self.prefix
        ):
            raise ValueError(
                "CheckpointPolicy.prefix must be a non-empty filename prefix, not a path."
            )
        for name in ("final", "portable"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"CheckpointPolicy.{name} must be a boolean.")
        if self.keep_last is not None:
            selected = _checkpoint_count(self.keep_last, "keep_last")
            object.__setattr__(self, "keep_last", selected)

    def due(self, increment: int, total: int) -> bool:
        selected = int(increment)
        return selected % self.every == 0 or (self.final and selected == int(total))

    def path(self, *, step_name: str, increment: int) -> Path:
        base = self.prefix or _safe_name(step_name)
        return self.directory / f"{base}-inc-{int(increment):08d}"

    def summary(self) -> dict[str, object]:
        return {
            "kind": "checkpoint_policy",
            "every": self.every,
            "directory": str(self.directory),
            "final": bool(self.final),
            "prefix": self.prefix,
            "keep_last": self.keep_last,
            "portable": bool(self.portable),
            "requested_rank_count_portable": bool(self.portable),
            "retention": (
                "all_scheduled_checkpoints"
                if self.keep_last is None
                else f"latest_{self.keep_last}_scheduled_checkpoints"
            ),
        }


def _checkpoint_count(value, name):
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        selected = operator.index(value)
    except TypeError:
        raise ValueError(
            f"CheckpointPolicy.{name} must be a positive integer."
        ) from None
    if selected <= 0:
        raise ValueError(f"CheckpointPolicy.{name} must be a positive integer.")
    return selected


def every(
    increments: int,
    *,
    directory="checkpoints",
    final: bool = True,
    prefix: str | None = None,
    keep_last: int | None = None,
    portable: bool = False,
) -> CheckpointPolicy:
    """Create an automatic policy for accepted time/load increments."""

    return CheckpointPolicy(
        every=increments,
        directory=Path(directory),
        final=final,
        prefix=prefix,
        keep_last=keep_last,
        portable=portable,
    )


def save_harmonic_sweep_checkpoint(
    path,
    *,
    step_name: str,
    frequencies,
    records,
    scientific_inputs,
    field_identity: dict[str, object],
    execution_events=(),
    comm=MPI.COMM_WORLD,
):
    """Atomically publish a partition-independent scalar sweep ledger.

    A direct harmonic frequency point has no history state needed by another
    point. The durable restart boundary is therefore accepted scalar evidence,
    not the last displacement field. This keeps the checkpoint portable across
    MPI partitions and rank counts without gathering one field per frequency.
    """

    from .provenance import content_fingerprint, scientific_input_manifest

    axis = _harmonic_frequency_axis(frequencies)
    input_manifest = _harmonic_scientific_input_manifest(
        scientific_inputs,
        scientific_input_manifest=scientific_input_manifest,
        content_fingerprint=content_fingerprint,
    )
    if not input_manifest["complete"]:
        missing = ", ".join(
            str(item["path"]) for item in input_manifest["missing"][:5]
        )
        raise ValueError(
            "Harmonic sweep checkpoint requires complete scientific-input "
            f"identity; unresolved inputs: {missing or 'unknown'}."
        )
    encoded_records = _encode_harmonic_records(records, axis)
    identity = json.loads(
        json.dumps(
            {
                "scientific_inputs": input_manifest,
                "field_identity": field_identity,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    identity_fingerprint = content_fingerprint(identity)
    local_fingerprint = content_fingerprint(
        {"identity": identity, "records": encoded_records}
    )
    fingerprints = comm.allgather(local_fingerprint)
    if any(item != fingerprints[0] for item in fingerprints[1:]):
        raise RuntimeError(
            "Harmonic sweep checkpoint records or identity differ across MPI ranks."
        )

    events = [
        event.as_dict() if hasattr(event, "as_dict") else dict(event)
        for event in execution_events
    ]
    manifest = _manifest_path(path)
    payload = {
        "schema": HARMONIC_SWEEP_CHECKPOINT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "software": {"name": "AgentFEM", "version": _software_version()},
        "step_kind": "direct_harmonic_frequency_sweep",
        "step_name": str(step_name),
        "rank_count_at_write": int(comm.size),
        "portable": True,
        "portability": (
            "scalar frequency evidence portable across MPI partitions, rank counts, "
            "and equivalent environments under the frozen sweep request; live "
            "finite-element fields are not stored"
        ),
        "frequency_axis": {
            "name": "frequency",
            "unit": "Hz",
            "values": list(axis),
            "canonical_order": "ascending",
        },
        "completed_indices": [item["index"] for item in encoded_records],
        "records": encoded_records,
        "execution_events": events,
        "identity": identity,
        "identity_fingerprint": identity_fingerprint,
        "field_state": "not_stored_scalar_ledger_only",
    }
    payload["payload_fingerprint"] = content_fingerprint(payload)
    root_error = None
    if comm.rank == 0:
        try:
            atomic_write_text(
                manifest,
                json.dumps(
                    payload,
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n",
            )
        except Exception as exc:  # pragma: no cover - filesystem failure
            root_error = f"{type(exc).__name__}: {exc}"
    root_error = comm.bcast(root_error, root=0)
    if root_error is not None:
        raise RuntimeError(
            f"Harmonic sweep checkpoint manifest write failed: {root_error}"
        )
    comm.barrier()
    return manifest


def load_harmonic_sweep_checkpoint(
    path,
    *,
    step_name: str,
    frequencies,
    scientific_inputs,
    field_identity: dict[str, object],
    comm=MPI.COMM_WORLD,
) -> dict[str, object]:
    """Validate and load a scalar harmonic sweep ledger without field mutation."""

    from .provenance import content_fingerprint, scientific_input_manifest

    axis = _harmonic_frequency_axis(frequencies)
    current_inputs = _harmonic_scientific_input_manifest(
        scientific_inputs,
        scientific_input_manifest=scientific_input_manifest,
        content_fingerprint=content_fingerprint,
    )
    if not current_inputs["complete"]:
        missing = ", ".join(
            str(item["path"]) for item in current_inputs["missing"][:5]
        )
        raise ValueError(
            "Harmonic sweep checkpoint requires complete scientific-input "
            f"identity; unresolved inputs: {missing or 'unknown'}."
        )
    current_identity = json.loads(
        json.dumps(
            {
                "scientific_inputs": current_inputs,
                "field_identity": field_identity,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    current_fingerprint = content_fingerprint(current_identity)
    fingerprints = comm.allgather(current_fingerprint)
    if any(item != fingerprints[0] for item in fingerprints[1:]):
        raise RuntimeError(
            "Current harmonic sweep identity differs across MPI ranks."
        )

    manifest = _manifest_path(path)
    response = None
    if comm.rank == 0:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            stored_fingerprint = payload.pop("payload_fingerprint", None)
            actual_fingerprint = content_fingerprint(payload)
            payload["payload_fingerprint"] = stored_fingerprint
            if stored_fingerprint != actual_fingerprint:
                raise ValueError("checkpoint payload fingerprint does not match")
            response = {"payload": payload, "error": None}
        except Exception as exc:
            response = {
                "payload": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    response = comm.bcast(response, root=0)
    if response["error"] is not None:
        raise RuntimeError(
            f"Harmonic sweep checkpoint manifest read failed: {response['error']}"
        )
    payload = response["payload"]
    if payload.get("schema") != HARMONIC_SWEEP_CHECKPOINT_SCHEMA:
        raise ValueError(
            "Unsupported harmonic sweep checkpoint schema. Version 1 ledgers "
            "did not bind the executable operator and constraint identity and "
            "cannot be resumed safely."
        )
    current_software = {"name": "AgentFEM", "version": _software_version()}
    if payload.get("software") != current_software:
        raise ValueError(
            "Harmonic sweep checkpoint software identity differs: "
            f"stored={payload.get('software')!r}, current={current_software!r}. "
            "No checkpoint migration was declared."
        )
    if payload.get("step_name") != str(step_name):
        raise ValueError(
            "Harmonic sweep checkpoint step name differs: "
            f"stored={payload.get('step_name')!r}, current={str(step_name)!r}."
        )
    stored_axis = tuple(float(value) for value in payload["frequency_axis"]["values"])
    if stored_axis != axis:
        raise ValueError("Harmonic sweep checkpoint frequency axis differs.")
    if payload.get("identity_fingerprint") != current_fingerprint:
        raise ValueError(
            "Harmonic sweep checkpoint scientific identity differs from the "
            "current model, operators, responses, or solver contract."
        )
    if payload.get("identity") != current_identity:
        raise ValueError("Harmonic sweep checkpoint identity record differs.")
    decoded = _decode_harmonic_records(payload.get("records", ()), axis)
    if tuple(payload.get("completed_indices", ())) != tuple(sorted(decoded)):
        raise ValueError("Harmonic sweep checkpoint completed-index ledger differs.")
    payload["records"] = decoded
    payload["manifest_path"] = str(manifest)
    return payload


def remove_harmonic_sweep_checkpoint(path, *, comm=MPI.COMM_WORLD) -> None:
    """Collectively remove exactly one typed scalar sweep manifest."""

    manifest = _manifest_path(path)
    error = None
    if comm.rank == 0:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if payload.get("schema") != HARMONIC_SWEEP_CHECKPOINT_SCHEMA:
                raise ValueError("Refusing to remove an unrelated checkpoint schema.")
            manifest.unlink()
        except Exception as exc:  # pragma: no cover - filesystem failure
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Harmonic sweep checkpoint removal failed: {error}")
    comm.barrier()


def _harmonic_frequency_axis(values) -> tuple[float, ...]:
    axis = tuple(float(value) for value in values)
    if not axis or any(not np.isfinite(value) or value < 0.0 for value in axis):
        raise ValueError(
            "Harmonic sweep checkpoint frequency axis must be finite, nonnegative, "
            "and non-empty."
        )
    if any(right <= left for left, right in zip(axis, axis[1:])):
        raise ValueError(
            "Harmonic sweep checkpoint frequency axis must be strictly increasing."
        )
    return axis


def _harmonic_scientific_input_manifest(
    value,
    *,
    scientific_input_manifest,
    content_fingerprint,
) -> dict[str, object]:
    """Remove declared rank-local evidence from a portable sweep identity."""

    manifest = scientific_input_manifest(
        value,
        label="harmonic_sweep_inputs",
        require_nonempty=True,
    )
    record = _partition_neutral_identity(manifest["record"])
    selected = {
        **manifest,
        "record": record,
    }
    selected["fingerprint"] = content_fingerprint(
        {"label": selected["label"], "record": record}
    )
    return selected


def _partition_neutral_identity(value):
    """Remove declared rank-local observations from scientific identity data."""

    if isinstance(value, (list, tuple)):
        return [_partition_neutral_identity(item) for item in value]
    if not isinstance(value, dict):
        return value
    selected = {
        str(name): _partition_neutral_identity(item)
        for name, item in value.items()
    }
    if selected.get("kind") == "boundary_region":
        selected.pop("local_facets", None)
    return selected


def _encode_harmonic_records(records, axis) -> list[dict[str, object]]:
    encoded = []
    seen = set()
    source = records.items() if hasattr(records, "items") else enumerate(records)
    for supplied_index, record in source:
        item = dict(record)
        index = int(item.get("index", supplied_index))
        if index in seen or index < 0 or index >= len(axis):
            raise ValueError("Harmonic sweep checkpoint contains an invalid index.")
        if float(item.get("frequency")) != axis[index]:
            raise ValueError(
                "Harmonic sweep checkpoint record frequency does not match its axis."
            )
        responses = {}
        for name, value in dict(item.get("responses", {})).items():
            selected = complex(value)
            if not np.isfinite(selected.real) or not np.isfinite(selected.imag):
                raise ValueError("Harmonic sweep response values must be finite.")
            responses[str(name)] = {
                "real": float(selected.real),
                "imaginary": float(selected.imag),
            }
        item["index"] = index
        item["frequency"] = axis[index]
        item["responses"] = responses
        encoded.append(
            json.loads(json.dumps(item, sort_keys=True, allow_nan=False))
        )
        seen.add(index)
    encoded.sort(key=lambda item: item["index"])
    return encoded


def _decode_harmonic_records(records, axis) -> dict[int, dict[str, object]]:
    decoded = {}
    for item in records:
        record = dict(item)
        index = int(record["index"])
        if index in decoded or index < 0 or index >= len(axis):
            raise ValueError("Harmonic sweep checkpoint contains an invalid index.")
        if float(record["frequency"]) != axis[index]:
            raise ValueError(
                "Harmonic sweep checkpoint record frequency does not match its axis."
            )
        responses = {}
        for name, value in dict(record.get("responses", {})).items():
            selected = dict(value)
            responses[str(name)] = complex(
                float(selected["real"]), float(selected["imaginary"])
            )
        record["responses"] = responses
        # Re-encoding is the compact finite-value and JSON-shape validator.
        _encode_harmonic_records({index: record}, axis)
        decoded[index] = record
    return decoded


def _transient_schema(auxiliary_state, *, rank_count=1):
    from ._checkpoint_arrays import contains_arrays

    if not contains_arrays(auxiliary_state):
        return TRANSIENT_CHECKPOINT_SCHEMA
    return (_TRANSIENT_ARRAY_CHECKPOINT_SCHEMA if rank_count == 1
            else _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA)


def save_transient_checkpoint(
    path,
    *,
    step_kind: str,
    step_name: str,
    procedure,
    dt: float,
    total_steps: int,
    completed_steps: int,
    state: dict[str, object],
    time_inputs: dict[str, object],
    component_names: tuple[str, ...] = (),
    accepted_times=(),
    execution_events=(),
    history_records=(),
    history_selection=None,
    auxiliary_state: dict[str, object] | None = None,
    portable: bool = False,
):
    """Write a transient restart, optionally with partition-independent state."""

    functions = {name: fields.unwrap(value) for name, value in state.items()}
    if not functions:
        raise ValueError("A transient checkpoint requires at least one state field.")
    comm = next(iter(functions.values())).function_space.mesh.comm
    from .provenance import collective_call, collective_canonical_record

    selected_time_inputs = collective_call(
        lambda: _checkpoint_time_inputs(time_inputs),
        comm=comm,
        label="validate transient time-input identity",
    )
    selected_time_inputs, names = collective_canonical_record(
        (selected_time_inputs, list(component_names)),
        comm=comm,
        label="transient time-input identity and component order",
    )
    auxiliary_schema = collective_call(
        lambda: _transient_schema(auxiliary_state, rank_count=comm.size), comm=comm,
        label="inspect transient auxiliary encoding",
    )
    schemas = comm.allgather(auxiliary_schema)
    if any(schema != schemas[0] for schema in schemas):
        raise ValueError("Transient auxiliary encoding differs across ranks.")
    if auxiliary_schema != TRANSIENT_CHECKPOINT_SCHEMA and portable:
        raise ValueError("Array auxiliary checkpoints require same-partition restart.")
    auxiliary_tree, auxiliary_arrays = collective_call(
        lambda: _encode_transient_auxiliary(auxiliary_state, auxiliary_schema),
        comm=comm, label="encode transient auxiliary state",
    )
    manifest = _manifest_path(path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    generation = comm.bcast(uuid4().hex[:16] if comm.rank == 0 else None, root=0)
    shard = manifest.with_name(
        f"{manifest.name.removesuffix('.checkpoint.json')}.{generation}."
        f"rank-{comm.rank:05d}.npz"
    )
    local_identity = None
    local_shard = None
    local_error = None
    auxiliary_record = None
    auxiliary_path = None
    try:
        atomic_savez(
            shard,
            **{name: value.x.array for name, value in functions.items()},
        )
        local_identity = {
            name: function_partition_identity(value)
            for name, value in functions.items()
        }
        local_shard = {
            "path": shard.name,
            "size": int(shard.stat().st_size),
            "sha256": _file_sha256(shard),
        }
        if auxiliary_arrays:
            auxiliary_path = shard.with_name(shard.stem + ".auxiliary.npz")
            atomic_savez(auxiliary_path, **auxiliary_arrays)
            auxiliary_record = {
                "path": auxiliary_path.name, "size": int(auxiliary_path.stat().st_size),
                "sha256": _file_sha256(auxiliary_path), "encoding": "numeric-tree.v1",
            }
    except Exception as exc:  # pragma: no cover - injected in MPI regression
        local_error = f"{type(exc).__name__}: {exc}"
    try:
        _raise_collective_checkpoint_error(comm, "write state shard", local_error)
    except Exception:
        _discard_unpublished_payloads(shard, auxiliary_path)
        raise
    identities = comm.gather(local_identity, root=0)
    shards = comm.gather(local_shard, root=0)
    auxiliary_by_rank = None
    if auxiliary_schema == _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA:
        auxiliary_by_rank = comm.gather({"tree": auxiliary_tree, "arrays": auxiliary_record}, root=0)
    portable_record = None
    portable_identities = None
    portability = "same mesh partition and MPI size"
    if portable:
        portable_record, portable_identities = _write_portable_state(
            manifest,
            generation=generation,
            functions=functions,
            comm=comm,
        )
        portability = (
            "nodal state portable across MPI partitions and rank counts; "
            "rank shards retained for same-partition restart"
        )
    metadata = {
        "schema": auxiliary_schema,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generation": generation,
        "software": {"name": "AgentFEM", "version": _software_version()},
        "step_kind": str(step_kind),
        "step_name": str(step_name),
        "procedure": (
            procedure.summary() if hasattr(procedure, "summary") else procedure
        ),
        "time_inputs": selected_time_inputs,
        **({"component_names": names} if names else {}),
        "dt": float(dt),
        "total_steps": int(total_steps),
        "completed_steps": int(completed_steps),
        "time": float(completed_steps) * float(dt),
        "rank_count": int(comm.size),
        "portable": bool(portable_record is not None),
        "portability": portability,
        "state_names": list(functions),
        "accepted_times": [float(value) for value in accepted_times],
        "execution_events": [
            event.as_dict() if hasattr(event, "as_dict") else dict(event)
            for event in execution_events
        ],
        "history_records": [dict(item) for item in history_records],
        **({"history_selection": history_selection} if history_selection is not None else {}),
        "auxiliary_state": None if auxiliary_schema == _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA else auxiliary_tree,
    }
    if auxiliary_record is not None and auxiliary_schema == _TRANSIENT_ARRAY_CHECKPOINT_SCHEMA:
        metadata["auxiliary_arrays"] = auxiliary_record
    root_error = None
    if comm.rank == 0:
        try:
            metadata["shards"] = list(shards)
            metadata["state_identity_by_rank"] = list(identities)
            if auxiliary_by_rank is not None:
                metadata["auxiliary_by_rank"] = auxiliary_by_rank
            if portable_record is not None:
                metadata["portable_state"] = portable_record
                metadata["portable_state_identity"] = portable_identities
            atomic_write_text(
                manifest,
                # Restart manifests can contain every accepted history row.
                # Whitespace is not evidence: retain every value/schema while
                # avoiding indentation amplification on WSL/network storage.
                json.dumps(metadata, separators=(",", ":"), sort_keys=True) + "\n",
            )
        except Exception as exc:  # pragma: no cover - filesystem failure
            root_error = f"{type(exc).__name__}: {exc}"
    root_error = comm.bcast(root_error, root=0)
    if root_error is not None:
        _discard_unpublished_payloads(shard, auxiliary_path)
        if comm.rank == 0 and portable_record is not None:
            _discard_unpublished_payloads(manifest.parent / portable_record["path"])
        raise RuntimeError(f"Transient checkpoint manifest write failed: {root_error}")
    return manifest


def _discard_unpublished_payloads(*paths):
    """Best-effort cleanup of this writer's exact new-generation paths only."""
    for path in paths:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # Do not mask the original publication failure.


def _encode_transient_auxiliary(value, schema):
    if schema in {_TRANSIENT_ARRAY_CHECKPOINT_SCHEMA, _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA}:
        from ._checkpoint_arrays import encode_tree
        return encode_tree(value)
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False)), {}


def _auxiliary_payload_path(manifest, record):
    name = record.get("path")
    if not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError("Auxiliary checkpoint payload must be a local filename.")
    path = manifest.parent / name
    prefix = manifest.name.removesuffix(".checkpoint.json") + "."
    if not name.startswith(prefix) or not name.endswith(".auxiliary.npz"):
        raise ValueError("Auxiliary payload filename does not belong to this checkpoint.")
    if path.is_symlink():
        raise ValueError("Auxiliary checkpoint payload must not be a symlink.")
    return path


def _decode_transient_auxiliary(manifest, metadata, comm):
    from ._checkpoint_arrays import decode_tree

    if metadata.get("rank_count") != comm.size or metadata.get("portable"):
        raise ValueError("Array auxiliary restart requires the same rank count and partition.")
    if metadata["schema"] == _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA:
        entries = metadata.get("auxiliary_by_rank")
        if not isinstance(entries, list) or len(entries) != comm.size:
            raise ValueError("Rank-local auxiliary checkpoint entries do not match rank count.")
        entry = entries[comm.rank]
        record, tree = entry["arrays"], entry["tree"]
    else:
        if comm.size != 1:
            raise ValueError("Array auxiliary schema v6 is serial and partition-bound.")
        record, tree = metadata.get("auxiliary_arrays", {}), metadata["auxiliary_state"]
    if record.get("encoding") != "numeric-tree.v1":
        raise ValueError("Unsupported auxiliary checkpoint encoding.")
    path = _auxiliary_payload_path(manifest, record)
    _validate_checkpoint_file(path, expected_size=int(record["size"]),
                              expected_digest=str(record["sha256"]))
    with np.load(path, allow_pickle=False) as arrays:
        return decode_tree(tree, arrays)


def load_transient_checkpoint(
    path,
    *,
    step_kind: str,
    step_name: str,
    procedure,
    dt: float,
    total_steps: int,
    state: dict[str, object],
    time_inputs: dict[str, object],
    component_names: tuple[str, ...] = (),
) -> dict[str, object]:
    """Restore a transient state after validating its scientific identity."""

    functions = {name: fields.unwrap(value) for name, value in state.items()}
    comm = next(iter(functions.values())).function_space.mesh.comm
    from .provenance import collective_call, collective_canonical_record

    expected_time_inputs = collective_call(
        lambda: _checkpoint_time_inputs(time_inputs),
        comm=comm,
        label="validate current transient time-input identity",
    )
    expected_time_inputs, names = collective_canonical_record(
        (expected_time_inputs, list(component_names)),
        comm=comm,
        label="current transient time-input identity and component order",
    )
    manifest = _manifest_path(path)
    payload = None
    if comm.rank == 0:
        try:
            payload = {
                "metadata": json.loads(manifest.read_text(encoding="utf-8")),
                "error": None,
            }
        except Exception as exc:
            payload = {
                "metadata": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    payload = comm.bcast(payload, root=0)
    if payload["error"] is not None:
        raise RuntimeError(
            f"Transient checkpoint manifest read failed: {payload['error']}"
        )
    metadata = payload["metadata"]
    stored_schema = metadata.get("schema")
    if stored_schema in _LEGACY_TRANSIENT_CHECKPOINT_SCHEMAS:
        raise ValueError(
            "Legacy transient checkpoint identity does not bind the coordinate "
            "and solution element semantics required by schema v4. Resume it "
            "with the AgentFEM version that created it, then write a new "
            "checkpoint; AgentFEM will not silently authorize that migration."
        )
    if stored_schema == _ELEMENT_BOUND_TRANSIENT_CHECKPOINT_SCHEMA:
        raise ValueError(
            "Transient checkpoint schema v4 does not bind the time-input "
            "identity required by schema v5. Resume it with the AgentFEM "
            "version that created it, then write a new checkpoint; AgentFEM "
            "will not guess whether its load or operator history matches."
        )
    if stored_schema not in {TRANSIENT_CHECKPOINT_SCHEMA, _TRANSIENT_ARRAY_CHECKPOINT_SCHEMA, _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA}:
        raise ValueError("Unsupported transient checkpoint schema.")
    if stored_schema in {_TRANSIENT_ARRAY_CHECKPOINT_SCHEMA, _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA}:
        # Validate all auxiliary data before assigning even a nodal field.
        metadata["auxiliary_state"] = collective_call(
            lambda: _decode_transient_auxiliary(manifest, metadata, comm),
            comm=comm, label="decode rank-local transient auxiliary state")
    elif metadata.get("auxiliary_arrays") is not None or metadata.get("auxiliary_by_rank") is not None:
        raise ValueError("Array auxiliary payload requires transient checkpoint schema v6 or v7.")
    expected_procedure = (
        procedure.summary() if hasattr(procedure, "summary") else procedure
    )
    expected_procedure = json.loads(json.dumps(expected_procedure, sort_keys=True))
    checks = {
        "step kind": (metadata.get("step_kind"), str(step_kind)),
        "step name": (metadata.get("step_name"), str(step_name)),
        "procedure": (metadata.get("procedure"), expected_procedure),
        "time inputs": (metadata.get("time_inputs"), expected_time_inputs),
        "time increment": (float(metadata.get("dt")), float(dt)),
        "total steps": (int(metadata.get("total_steps")), int(total_steps)),
        "state names": (tuple(metadata.get("state_names", ())), tuple(functions)),
        "component order": (metadata.get("component_names", []), names),
    }
    for label, (stored, current) in checks.items():
        if stored != current:
            raise ValueError(
                f"Transient checkpoint {label} differs: stored={stored!r}, "
                f"current={current!r}."
            )
    same_rank_count = int(metadata.get("rank_count")) == int(comm.size)
    partition_compatible = same_rank_count
    if same_rank_count:
        try:
            stored_identity = metadata["state_identity_by_rank"][comm.rank]
            for name, function in functions.items():
                current_identity = function_partition_identity(function)
                if stored_identity[name] != current_identity:
                    partition_compatible = False
        except (KeyError, IndexError, TypeError):
            partition_compatible = False
    partition_compatible = bool(
        comm.allreduce(bool(partition_compatible), op=MPI.LAND)
    )
    if partition_compatible:
        _restore_partition_shard(
            manifest,
            metadata=metadata,
            functions=functions,
            comm=comm,
        )
        metadata["restart_mode"] = "same_partition_rank_shard"
    elif metadata.get("portable") and metadata.get("portable_state"):
        _restore_portable_state(
            manifest,
            metadata=metadata,
            functions=functions,
            comm=comm,
        )
        metadata["restart_mode"] = "portable_coordinate_keyed_state"
    else:
        raise ValueError(
            "Transient checkpoint MPI size or mesh partition differs and no "
            "portable state was written. Save with portable=True to permit "
            "cross-partition restart."
        )
    metadata["manifest_path"] = str(manifest)
    return metadata


def _checkpoint_time_inputs(record: dict[str, object]) -> dict[str, object]:
    """Require one archive-safe, restart-bound time-input declaration."""

    try:
        selected = json.loads(
            json.dumps(
                record,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "AFM-CHECKPOINT-TIME-001: time-input evidence must be finite JSON "
            "data before a transient checkpoint can be written or restored."
        ) from error
    if selected.get("kind") != "time_input_plan":
        raise ValueError(
            "AFM-CHECKPOINT-TIME-001: transient checkpoints require a "
            "time_input_plan identity."
        )
    if not bool(selected.get("restart_identity_bound")):
        missing = [
            str(item.get("name", "time_input"))
            for item in selected.get("updates", ())
            if item.get("identity") is None
        ]
        raise ValueError(
            "AFM-CHECKPOINT-TIME-001: every time-dependent input requires a "
            "stable identity before restart can be trusted; missing identity "
            f"for {missing or ['unknown time input']}."
        )
    return selected


def save_portable_state_bundle(path, *, state: dict[str, object]) -> dict[str, object]:
    """Collectively publish a portable nodal-state bundle.

    This small public primitive lets stateful procedures compose their nodal
    field with a separately versioned integration-point archive.  The caller
    publishes its scientific manifest only after both payloads exist.
    """

    functions = {name: fields.unwrap(value) for name, value in state.items()}
    if not functions:
        raise ValueError("A portable state bundle requires at least one field.")
    comm = next(iter(functions.values())).function_space.mesh.comm
    manifest = _manifest_path(path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    generation = comm.bcast(uuid4().hex[:16] if comm.rank == 0 else None, root=0)
    record, identities = _write_portable_state(
        manifest,
        generation=generation,
        functions=functions,
        comm=comm,
    )
    return {
        "generation": generation,
        "record": record,
        "identities": identities,
        "manifest": str(manifest),
    }


def load_portable_state_bundle(
    path,
    *,
    state: dict[str, object],
    record: dict[str, object],
    identities: dict[str, object],
) -> None:
    """Collectively restore a bundle written by :func:`save_portable_state_bundle`."""

    functions = {name: fields.unwrap(value) for name, value in state.items()}
    if not functions:
        raise ValueError("A portable state bundle requires at least one field.")
    comm = next(iter(functions.values())).function_space.mesh.comm
    _restore_portable_state(
        _manifest_path(path),
        metadata={
            "portable_state": record,
            "portable_state_identity": identities,
        },
        functions=functions,
        comm=comm,
    )


def checkpoint_file_record(path) -> dict[str, object]:
    """Describe one checkpoint payload by name, size, and digest."""

    selected = Path(path)
    return {
        "path": selected.name,
        "size": int(selected.stat().st_size),
        "sha256": _file_sha256(selected),
    }


def validate_checkpoint_record(directory, record: dict[str, object]) -> Path:
    """Validate and return a payload referenced by a scientific manifest."""

    selected = Path(directory) / str(record["path"])
    _validate_checkpoint_file(
        selected,
        expected_size=int(record["size"]),
        expected_digest=str(record["sha256"]),
    )
    return selected


def _write_portable_state(manifest, *, generation, functions, comm):
    """Write a coordinate-keyed nodal state alongside rank-local shards."""

    local_payload = None
    local_error = None
    try:
        local_payload = {
            name: _portable_local_field(function)
            for name, function in functions.items()
        }
    except Exception as exc:
        local_error = f"{type(exc).__name__}: {exc}"
    _raise_collective_checkpoint_error(
        comm,
        "prepare portable state",
        local_error,
    )
    identities = {
        name: function_portable_identity(function)
        for name, function in functions.items()
    }
    gathered = comm.gather(local_payload, root=0)
    response = None
    if comm.rank == 0:
        portable_path = manifest.with_name(
            f"{manifest.name.removesuffix('.checkpoint.json')}.{generation}."
            "portable.npz"
        )
        try:
            arrays = {}
            index = {}
            for field_index, name in enumerate(functions):
                modes = {item[name]["key_mode"] for item in gathered}
                if len(modes) != 1:
                    raise ValueError(
                        f"Portable field {name!r} has inconsistent key modes."
                    )
                coordinates = np.concatenate(
                    [item[name]["coordinates"] for item in gathered], axis=0
                )
                values = np.concatenate(
                    [item[name]["values"] for item in gathered], axis=0
                )
                order = _coordinate_order(coordinates)
                coordinates = coordinates[order]
                values = values[order]
                if _has_duplicate_coordinates(coordinates):
                    raise ValueError(
                        f"Portable field {name!r} has duplicate owned dof coordinates."
                    )
                coordinate_key = f"field_{field_index}_coordinates"
                value_key = f"field_{field_index}_values"
                arrays[coordinate_key] = coordinates
                arrays[value_key] = values
                index[name] = {
                    "coordinates": coordinate_key,
                    "values": value_key,
                    "rows": int(len(coordinates)),
                    "components": int(values.shape[1]),
                    "key_mode": modes.pop(),
                }
            atomic_savez(portable_path, **arrays)
            response = {
                "record": {
                    "path": portable_path.name,
                    "size": int(portable_path.stat().st_size),
                    "sha256": _file_sha256(portable_path),
                    "storage": "root_gathered_coordinate_keyed_npz",
                    "index": index,
                },
                "identities": identities,
                "error": None,
            }
        except Exception as exc:
            response = {
                "record": None,
                "identities": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    response = comm.bcast(response, root=0)
    if response["error"] is not None:
        raise RuntimeError(
            "Transient checkpoint portable state write failed: "
            f"{response['error']}"
        )
    return response["record"], response["identities"]


def _restore_partition_shard(manifest, *, metadata, functions, comm) -> None:
    shard_record = metadata["shards"][comm.rank]
    if isinstance(shard_record, str):
        shard = manifest.parent / shard_record
        expected_size = None
        expected_digest = None
    else:
        shard = manifest.parent / shard_record["path"]
        expected_size = int(shard_record["size"])
        expected_digest = str(shard_record["sha256"])
    restored = None
    error = None
    try:
        _validate_checkpoint_file(
            shard,
            expected_size=expected_size,
            expected_digest=expected_digest,
        )
        with np.load(shard, allow_pickle=False) as data:
            restored = {}
            for name, function in functions.items():
                values = np.asarray(data[name]).copy()
                if values.shape != function.x.array.shape:
                    raise ValueError(
                        f"array for {name!r} has an incompatible shape"
                    )
                if values.dtype != function.x.array.dtype or not np.isfinite(values).all():
                    raise ValueError(f"array for {name!r} has an incompatible dtype or non-finite values")
                restored[name] = values
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _raise_collective_checkpoint_error(comm, "read state shard", error)
    for name, function in functions.items():
        function.x.array[:] = restored[name]
        function.x.scatter_forward()


def _restore_portable_state(manifest, *, metadata, functions, comm) -> None:
    record = metadata["portable_state"]
    portable_path = manifest.parent / record["path"]
    error = None
    try:
        _validate_checkpoint_file(
            portable_path,
            expected_size=int(record["size"]),
            expected_digest=str(record["sha256"]),
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _raise_collective_checkpoint_error(comm, "validate portable state file", error)

    # Identity construction contains communicator-wide operations.  Never let
    # one rank leave this loop after a local mismatch while its peers continue
    # into the next field identity: doing so pairs different MPI collectives
    # and deadlocks before the collective error reporter can run.
    expected_identity = metadata["portable_state_identity"]
    identity_errors = []
    for name, function in functions.items():
        try:
            current_identity = function_portable_identity(function)
            if expected_identity[name] != current_identity:
                identity_errors.append(
                    f"portable mesh/function identity for {name!r} differs"
                )
        except Exception as exc:
            identity_errors.append(f"{name!r}: {type(exc).__name__}: {exc}")
    _raise_collective_checkpoint_error(
        comm,
        "validate portable state identity",
        "; ".join(identity_errors) if identity_errors else None,
    )

    # Cell-local key preparation may also contain collectives (for example for
    # discontinuous modal pressure fields).  Complete it for every field on
    # every rank before any rank is allowed to report a local mapping error.
    local_fields = {}
    local_field_errors = []
    for name, function in functions.items():
        try:
            local_fields[name] = _portable_local_field(function)
        except Exception as exc:
            local_field_errors.append(f"{name!r}: {type(exc).__name__}: {exc}")
    _raise_collective_checkpoint_error(
        comm,
        "prepare portable state keys",
        "; ".join(local_field_errors) if local_field_errors else None,
    )

    restored = None
    error = None
    try:
        with np.load(portable_path, allow_pickle=False) as data:
            restored = {}
            for name, function in functions.items():
                selected = record["index"][name]
                stored_coordinates = np.asarray(data[selected["coordinates"]])
                stored_values = np.asarray(data[selected["values"]])
                local = local_fields[name]
                if selected.get("key_mode") != local["key_mode"]:
                    raise ValueError(
                        f"portable state key mode for {name!r} differs"
                    )
                indices = _portable_key_indices(
                    stored_coordinates,
                    local["coordinates"],
                    key_mode=str(selected.get("key_mode", "")),
                    coordinate_columns=int(
                        function.function_space.mesh.geometry.dim
                    ),
                    field_name=name,
                )
                restored[name] = stored_values[np.asarray(indices, dtype=np.int64)]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _raise_collective_checkpoint_error(comm, "map portable state", error)
    for name, function in functions.items():
        V = function.function_space
        owned = int(V.dofmap.index_map.size_local)
        block_size = int(V.dofmap.index_map_bs)
        function.x.array[: owned * block_size] = restored[name].reshape(-1)
        function.x.scatter_forward()


def _portable_key_indices(
    stored_coordinates,
    local_coordinates,
    *,
    key_mode: str,
    coordinate_columns: int,
    field_name: str,
) -> list[int]:
    """Map local durable keys to one archived row without ambiguous recovery."""

    stored = np.asarray(stored_coordinates)
    local = np.asarray(local_coordinates)
    if stored.ndim != 2 or local.ndim != 2 or stored.shape[1] != local.shape[1]:
        raise ValueError(f"portable state for {field_name!r} has incompatible key shapes")
    lookup = {row.tobytes(): index for index, row in enumerate(stored)}
    if len(lookup) != len(stored):
        raise ValueError(f"portable state for {field_name!r} contains duplicate keys")
    indices = []
    for row in local:
        key = row.tobytes()
        if key in lookup:
            indices.append(lookup[key])
            continue
        # A high-order physical node can fall on opposite sides of the same
        # rounding boundary when an otherwise identical curved mesh is
        # repartitioned.  Its durable integer key then differs by exactly one
        # quantum.  Admit that narrow case only for coordinate-based keys and
        # only when the neighbouring stored key is unique.  Cell ids, local
        # modal ids, and augmented source-node ids remain exact.
        if not key_mode.startswith("quantized_physical_dof_coordinate"):
            raise ValueError(
                f"portable state for {field_name!r} lacks a local dof coordinate"
            )
        differences = np.abs(
            np.asarray(stored, dtype=np.int64) - np.asarray(row, dtype=np.int64)
        )
        nearby = np.all(
            differences[:, :coordinate_columns] <= 1,
            axis=1,
        )
        if differences.shape[1] > coordinate_columns:
            nearby &= np.all(
                differences[:, coordinate_columns:] == 0,
                axis=1,
            )
        candidates = np.flatnonzero(nearby)
        if candidates.size != 1:
            raise ValueError(
                f"portable state for {field_name!r} lacks one unique local "
                "dof coordinate within the one-quantum partition tolerance; "
                f"candidates={int(candidates.size)}"
            )
        indices.append(int(candidates[0]))
    if len(set(indices)) != len(indices):
        raise ValueError(f"portable state for {field_name!r} has a many-to-one key mapping")
    return indices


def _selection_fingerprint(function, indices, *, portable, keys):
    """Identify the observed scalar rows in the checkpoint's own numbering."""
    from hashlib import sha256

    space = fields.unwrap(function).function_space
    comm = space.mesh.comm
    rows = np.asarray(indices, dtype=np.int64)
    if portable:
        # Use the same keys as the saved state, including input IDs for
        # coincident nodes. Resolve once for all support channels.
        if not keys:
            keys.update(_portable_local_field(function))
        blocks, components = np.divmod(rows, space.dofmap.index_map_bs)
        local = np.column_stack((keys["coordinates"][blocks], components))
        table = np.concatenate(comm.allgather(local))
        data = table[_coordinate_order(table)]
        return sha256(np.asarray(data, dtype="<i8").tobytes()).hexdigest()
    # A partition-bound checkpoint already verifies the rank and DOF layout.
    local = sha256(np.asarray(np.sort(rows), dtype="<i8").tobytes()).digest()
    return sha256(b"".join(comm.allgather(local))).hexdigest()


def _portable_local_field(function) -> dict[str, np.ndarray]:
    function = fields.unwrap(function)
    V = function.function_space
    from .elements import describe_element
    if describe_element(V).mixed:
        return _portable_local_mixed_field(function)
    index_map = V.dofmap.index_map
    owned = int(index_map.size_local)
    block_size = int(V.dofmap.index_map_bs)
    if int(V.dofmap.bs) != block_size:
        raise NotImplementedError(
            "Portable checkpoints currently require a blocked nodal space, "
            "not a mixed/subspace dof layout."
        )
    try:
        coordinates = np.asarray(V.tabulate_dof_coordinates(), dtype=np.float64)
    except RuntimeError as exc:
        coordinate_keys = _owned_cell_local_dof_keys(function, cause=exc)
        key_mode = "original_physical_cell_and_local_dof"
        layout_identity = _cell_local_layout_identity(V.mesh)
    else:
        layout_identity = None
        if coordinates.shape[0] < owned:
            raise ValueError(
                "Function space does not expose every owned dof coordinate."
            )
        coordinates = np.ascontiguousarray(
            coordinates[:owned, : int(V.mesh.geometry.dim)]
        )
        coordinate_keys = _quantized_coordinate_keys(coordinates, V.mesh)
        gathered_keys = V.mesh.comm.allgather(coordinate_keys)
        global_keys = np.concatenate(gathered_keys, axis=0)
        if _has_duplicate_coordinates(global_keys):
            source_ids = _owned_p1_input_node_ids(function)
            coordinate_keys = np.column_stack((coordinate_keys, source_ids))
            key_mode = "quantized_physical_dof_coordinate_and_input_node_id"
            gathered_augmented = V.mesh.comm.allgather(coordinate_keys)
            if _has_duplicate_coordinates(
                np.concatenate(gathered_augmented, axis=0)
            ):
                raise NotImplementedError(
                    "Portable state cannot distinguish coincident owned dofs "
                    "even after adding their input-node identities."
                )
        else:
            key_mode = "quantized_physical_dof_coordinate_and_block_component"
    values = np.asarray(
        function.x.array[: owned * block_size]
    ).reshape((owned, block_size)).copy()
    result = {
        "coordinates": coordinate_keys,
        "values": values,
        "key_mode": key_mode,
    }
    if layout_identity is not None:
        result["cell_local_layout"] = layout_identity
    return result


def _portable_local_mixed_field(function):
    """Retain independent subspace/component identities in parent DOF order.

    Only children already admitted by the coordinate-key contract are used.
    CR1 midpoint DOFs satisfy that contract; arbitrary facet moments and modal
    children do not acquire an invented coordinate representation here.
    """
    from dolfinx import fem
    V = function.function_space
    owned = int(V.dofmap.index_map.size_local)
    if int(V.dofmap.index_map_bs) != 1 or int(V.dofmap.bs) != 1:
        raise NotImplementedError("Portable mixed state requires an unblocked parent layout.")
    children = []
    for index in range(V.num_sub_spaces):
        space, parent_map = V.sub(index).collapse()
        parent_map = np.asarray(parent_map, dtype=np.int64).reshape(-1)
        child = fem.Function(space)
        child.x.array[:] = function.x.array[parent_map]
        local = _portable_local_field(child)
        children.append((local, parent_map))
    if any(not item[0]["key_mode"].startswith("quantized_physical_dof_coordinate")
           for item in children):
        raise NotImplementedError("Portable mixed state currently requires coordinate-keyed subspaces.")
    width = max(item[0]["coordinates"].shape[1] for item in children)
    gdim = int(V.mesh.geometry.dim)
    keys = np.full((owned, width+2), -1, dtype=np.int64)
    assigned = np.zeros(owned, dtype=bool)
    error = None
    try:
        for index, (local, parent_map) in enumerate(children):
            blocks, components = local["values"].shape
            for component in range(components):
                parent = parent_map[component:blocks*components:components]
                if np.any(parent >= owned) or np.any(assigned[parent]):
                    raise ValueError("Mixed subspace ownership does not match its parent.")
                child_keys = local["coordinates"]
                keys[parent, :gdim] = child_keys[:, :gdim]
                keys[parent, gdim:gdim+2] = (index, component)
                keys[parent, gdim+2:gdim+2+child_keys.shape[1]-gdim] = child_keys[:, gdim:]
                assigned[parent] = True
        if not np.all(assigned):
            raise ValueError("Mixed subspaces do not cover every owned parent DOF.")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _raise_collective_checkpoint_error(V.mesh.comm, "map mixed subspace keys", error)
    return {"coordinates": keys, "values": function.x.array[:owned].reshape(-1, 1).copy(),
            "key_mode": "quantized_physical_dof_coordinate_and_mixed_subspace_component"}


def _owned_cell_local_dof_keys(function, *, cause: Exception) -> np.ndarray:
    """Key discontinuous moment dofs by stable physical cell and local mode.

    Some valid finite elements, including DPC pressure modes, own integral
    moments rather than point-evaluation nodes and therefore cannot expose dof
    coordinates.  Such a space is portable only when every owned block dof is
    local to exactly one owned physical cell.  Continuous/shared layouts fail
    closed instead of receiving an order-dependent identity.
    """

    V = function.function_space
    domain = V.mesh
    _require_cell_interior_dof_layout(V, cause=cause)
    dof_map = V.dofmap.index_map
    owned_dofs = int(dof_map.size_local)
    cell_map = domain.topology.index_map(domain.topology.dim)
    owned_cells = int(cell_map.size_local)
    local_cells = owned_cells + int(cell_map.num_ghosts)
    original_cells = np.asarray(
        domain.topology.original_cell_index,
        dtype=np.int64,
    )
    if len(original_cells) < owned_cells:
        raise RuntimeError(
            "Mesh does not expose every owned physical-cell identity."
        ) from cause
    keys = np.full((owned_dofs, 2), -1, dtype=np.int64)
    assigned = np.zeros(owned_dofs, dtype=bool)
    for cell in range(local_cells):
        cell_dofs = np.asarray(V.dofmap.cell_dofs(cell), dtype=np.int64)
        for local_dof, dof in enumerate(cell_dofs):
            if dof >= owned_dofs:
                continue
            if cell >= owned_cells:
                raise NotImplementedError(
                    "Portable non-pointwise state requires cell-local ownership; "
                    "an owned dof is also attached to a ghost cell."
                ) from cause
            if assigned[dof]:
                raise NotImplementedError(
                    "Portable non-pointwise state requires cell-local dofs; "
                    "an owned dof is shared by multiple cells."
                ) from cause
            keys[dof] = (int(original_cells[cell]), int(local_dof))
            assigned[dof] = True
    if not np.all(assigned):
        missing = np.flatnonzero(~assigned)[:8].tolist()
        raise NotImplementedError(
            "Portable non-pointwise state could not assign every owned dof "
            f"to one physical cell; missing local dofs={missing}."
        ) from cause
    gathered = domain.comm.allgather(keys)
    global_keys = np.concatenate(gathered, axis=0)
    if _has_duplicate_coordinates(global_keys):
        raise RuntimeError(
            "Portable cell-local dof identities are not globally unique."
        )
    return np.ascontiguousarray(keys)


def _require_cell_interior_dof_layout(V, *, cause: Exception) -> None:
    """Prove that a non-pointwise element stores only cell-interior modes."""

    element = getattr(V.element, "basix_element", None)
    if element is None:
        raise NotImplementedError(
            "Portable non-pointwise state requires a Basix element whose "
            "topological dof ownership can be inspected."
        ) from cause
    entity_dofs = element.entity_dofs
    tdim = int(V.mesh.topology.dim)
    if len(entity_dofs) <= tdim or len(entity_dofs[tdim]) != 1:
        raise NotImplementedError(
            "Portable non-pointwise state requires one inspectable "
            "top-dimensional cell entity."
        ) from cause
    lower_dimensional_dofs = [
        int(dof)
        for dimension in range(tdim)
        for entity in entity_dofs[dimension]
        for dof in entity
    ]
    cell_dofs = [int(dof) for dof in entity_dofs[tdim][0]]
    expected = list(range(int(element.dim)))
    if lower_dimensional_dofs or sorted(cell_dofs) != expected:
        raise NotImplementedError(
            "Portable non-pointwise state requires every dof to belong only "
            "to the top-dimensional cell interior; facet/edge/vertex moments "
            "are not a partition-independent fallback."
        ) from cause
    if not bool(element.dof_transformations_are_identity):
        raise NotImplementedError(
            "Portable non-pointwise state requires identity dof "
            "transformations; orientation-dependent cell moments need an "
            "explicit portable transformation contract."
        ) from cause


def _cell_local_layout_identity(domain) -> dict[str, object]:
    """Bind cell-local modal coefficients to their reference-cell frames."""

    topology = domain.topology
    cell_map = topology.index_map(topology.dim)
    owned_cells = int(cell_map.size_local)
    original_cells = np.asarray(topology.original_cell_index, dtype=np.int64)
    geometry_dofmap = np.asarray(domain.geometry.dofmaps[0])
    input_indices = np.asarray(domain.geometry.input_global_indices, dtype=np.int64)
    local_records = []
    for cell in range(owned_cells):
        source_nodes = np.asarray(
            input_indices[geometry_dofmap[cell]],
            dtype="<i8",
        )
        local_records.append(
            (int(original_cells[cell]), np.ascontiguousarray(source_nodes).tobytes())
        )
    records = []
    for rank_records in domain.comm.allgather(local_records):
        records.extend(rank_records)
    records.sort(key=lambda item: item[0])
    original_ids = np.asarray([item[0] for item in records], dtype=np.int64)
    if len(np.unique(original_ids)) != len(original_ids):
        raise RuntimeError(
            "Portable cell-local layout contains duplicate physical-cell ids."
        )
    digest = sha256()
    for original_cell, source_nodes in records:
        digest.update(np.asarray([original_cell], dtype="<i8").tobytes())
        digest.update(source_nodes)
    return {
        "key": "original_physical_cell_and_ordered_input_geometry",
        "global_cells": int(len(records)),
        "sha256": digest.hexdigest(),
    }


def function_portable_identity(function) -> dict[str, object]:
    """Return an MPI-partition-independent identity for a nodal field."""

    function = fields.unwrap(function)
    V = function.function_space
    local = _portable_local_field(function)
    counts = V.mesh.comm.allgather(int(len(local["coordinates"])))
    identity = {
        "schema": "agentfem.function-portable-identity.v2",
        # Keep the readable historical field while the structured identity
        # owns compatibility decisions.
        "element": str(V.ufl_element()),
        "element_identity": _function_element_identity(V),
        "value_shape": list(function.ufl_shape),
        "block_size": int(V.dofmap.index_map_bs),
        "global_block_dofs": int(sum(counts)),
        "mesh": mesh_portable_identity(V.mesh),
        "key": local["key_mode"],
    }
    if "cell_local_layout" in local:
        identity["cell_local_layout"] = local["cell_local_layout"]
    return identity


def _owned_p1_input_node_ids(function) -> np.ndarray:
    """Map owned blocked P1 dofs to durable mesh-input node ids."""

    V = function.function_space
    domain = V.mesh
    owned = int(V.dofmap.index_map.size_local)
    if int(V.dofmap.bs) != int(V.dofmap.index_map_bs):
        raise NotImplementedError(
            "Coincident portable state requires a blocked nodal space."
        )
    geometry_maps = getattr(domain.geometry, "dofmaps", None)
    geometry_dofmap = (
        domain.geometry.dofmap if geometry_maps is None else geometry_maps[0]
    )
    input_indices = np.asarray(domain.geometry.input_global_indices, dtype=np.int64)
    source = np.full(owned, -1, dtype=np.int64)
    cell_map = domain.topology.index_map(domain.topology.dim)
    for cell in range(int(cell_map.size_local + cell_map.num_ghosts)):
        geometry_dofs = np.asarray(geometry_dofmap[cell], dtype=int)
        field_dofs = np.asarray(V.dofmap.cell_dofs(cell), dtype=int)
        if geometry_dofs.size != field_dofs.size:
            raise NotImplementedError(
                "Coincident portable keys require first-order nodal geometry "
                "and a first-order blocked field."
            )
        for geometry_dof, field_dof in zip(
            geometry_dofs, field_dofs, strict=True
        ):
            if int(field_dof) >= owned:
                continue
            node = int(input_indices[int(geometry_dof)])
            previous = int(source[int(field_dof)])
            if previous not in {-1, node}:
                raise RuntimeError(
                    "One owned field dof maps to inconsistent input-node ids."
                )
            source[int(field_dof)] = node
    missing = np.flatnonzero(source < 0)
    if missing.size:
        raise NotImplementedError(
            "Coincident portable state lacks input identity for owned dofs: "
            f"{missing.tolist()}."
        )
    return source


def _cell_geometry_signatures(geometry, connectivity, *, policy, chunk_scalars=65536):
    """Preserve v2 cell hashes while batching quantization and node ordering.

    Bound intermediate coordinate arrays independently of mesh size. SHA-256
    still consumes each cell's contiguous int64 bytes in the original order.
    """
    lower, tolerance = policy
    width = connectivity.shape[1] * geometry.shape[1]
    chunk_cells = max(1, chunk_scalars // max(1, width))
    signatures = []
    for start in range(0, len(connectivity), chunk_cells):
        points = np.asarray(geometry[connectivity[start:start+chunk_cells]], dtype=np.float64)
        keys = np.rint((points - lower) / tolerance).astype(np.int64)
        order = np.lexsort(tuple(keys[:, :, axis] for axis in reversed(range(keys.shape[2]))), axis=1)
        ordered = np.take_along_axis(keys, order[:, :, None], axis=1)
        signatures.extend(sha256(np.ascontiguousarray(cell).tobytes()).hexdigest() for cell in ordered)
    return signatures


def mesh_portable_identity(domain) -> dict[str, object]:
    """Hash cell geometry independently of local numbering and partition.

    The legacy connectivity digest is retained for human comparison with
    historical benchmark records. Compatibility is owned by ``mesh_sha256``,
    which additionally binds the active coordinate finite element.
    """

    topology = domain.topology
    cell_map = topology.index_map(topology.dim)
    geometry_dofmap = np.asarray(domain.geometry.dofmaps[0])
    geometry = np.asarray(domain.geometry.x)[:, : int(domain.geometry.dim)]
    coordinate_policy = _coordinate_key_policy(domain)
    local_signatures = _cell_geometry_signatures(geometry,
        geometry_dofmap[:int(cell_map.size_local)], policy=coordinate_policy)
    signatures = []
    from ._mpi_collectives import object_allgather
    for rank_values in object_allgather(domain.comm, local_signatures):
        signatures.extend(rank_values)
    signatures.sort()
    digest = sha256()
    digest.update(str(topology.cell_name()).encode("utf-8"))
    for signature in signatures:
        digest.update(signature.encode("ascii"))
    identity = {
        "schema": "agentfem.mesh-portable-identity.v2",
        "topology_dimension": int(topology.dim),
        "geometry_dimension": int(domain.geometry.dim),
        "cell_type": str(topology.cell_name()),
        "coordinate_element": _coordinate_element_identity(domain),
        "global_cells": int(len(signatures)),
        "geometry_connectivity_hash": digest.hexdigest(),
        "coordinate_key": "relative_bounds_scaled_int64",
        "cell_node_order": "coordinate_sorted_partition_neutral",
    }
    identity["mesh_sha256"] = _json_fingerprint(identity)
    return identity


def _coordinate_key_policy(domain) -> tuple[np.ndarray, float]:
    # The receive buffers below are float64. Use that same MPI datatype for
    # local extrema even when a caller supplies single-precision geometry.
    geometry = np.asarray(domain.geometry.x, dtype=np.float64)[:, : int(domain.geometry.dim)]
    gdim = int(domain.geometry.dim)
    local_min = np.min(geometry, axis=0) if len(geometry) else np.full(gdim, np.inf)
    local_max = np.max(geometry, axis=0) if len(geometry) else np.full(gdim, -np.inf)
    global_min = np.empty(gdim, dtype=np.float64)
    global_max = np.empty(gdim, dtype=np.float64)
    domain.comm.Allreduce(local_min, global_min, op=MPI.MIN)
    domain.comm.Allreduce(local_max, global_max, op=MPI.MAX)
    span = float(np.max(global_max - global_min))
    coordinate_scale = max(
        span,
        float(np.max(np.abs(global_min))),
        float(np.max(np.abs(global_max))),
        np.finfo(np.float64).tiny,
    )
    tolerance = max(
        np.finfo(np.float64).tiny,
        64.0 * np.finfo(np.float64).eps * coordinate_scale,
    )
    return global_min, tolerance


def _quantized_coordinate_keys(coordinates, domain, *, policy=None) -> np.ndarray:
    """Return partition-stable integer keys tolerant of mesh-build roundoff."""

    selected = np.asarray(coordinates, dtype=np.float64)
    gdim = int(domain.geometry.dim)
    global_min, tolerance = policy or _coordinate_key_policy(domain)
    return np.rint((selected[:, :gdim] - global_min) / tolerance).astype(np.int64)


def _coordinate_order(coordinates) -> np.ndarray:
    selected = np.asarray(coordinates)
    if selected.ndim != 2:
        raise ValueError("Coordinate keys require a two-dimensional array.")
    return np.lexsort(
        tuple(selected[:, axis] for axis in reversed(range(selected.shape[1])))
    )


def _has_duplicate_coordinates(coordinates) -> bool:
    selected = np.asarray(coordinates)
    if len(selected) < 2:
        return False
    ordered = selected[_coordinate_order(selected)]
    return bool(np.any(np.all(ordered[1:] == ordered[:-1], axis=1)))


def _retention_payload_path(manifest, name, *, generation=None):
    """Admit only this checkpoint's local regular payload before any deletion."""
    if (not isinstance(name, str) or Path(name).name != name
            or "/" in name or "\\" in name or name in {"", ".", ".."}):
        raise ValueError("Checkpoint retention requires a local payload filename.")
    prefix = manifest.name.removesuffix(".checkpoint.json") + "."
    if generation is not None:
        if (not isinstance(generation, str) or len(generation) != 16
                or any(character not in "0123456789abcdef" for character in generation)):
            raise ValueError("Checkpoint retention has an invalid generation identity.")
        prefix += generation + "."
    if not name.startswith(prefix) or not name.endswith(".npz"):
        raise ValueError("Payload does not belong to this checkpoint generation.")
    payload = manifest.parent / name
    if payload.is_symlink() or (payload.exists() and not payload.is_file()):
        raise ValueError("Checkpoint retention requires regular payload files.")
    return payload


def _remove_transient_checkpoint(path, *, comm) -> None:
    """Collectively remove one published manifest and exactly its shards.

    The manifest is removed last. This narrow operation is used only by an
    explicit retention policy after a newer checkpoint has been published.
    """

    manifest = _manifest_path(path)
    error = None
    if comm.rank == 0:
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            if metadata.get("schema") not in {
                TRANSIENT_CHECKPOINT_SCHEMA, _TRANSIENT_ARRAY_CHECKPOINT_SCHEMA,
                _TRANSIENT_RANK_ARRAY_CHECKPOINT_SCHEMA,
                _ELEMENT_BOUND_TRANSIENT_CHECKPOINT_SCHEMA,
                *_LEGACY_TRANSIENT_CHECKPOINT_SCHEMAS,
            }:
                raise ValueError("Refusing to remove an unrelated checkpoint schema.")
            auxiliary = metadata.get("auxiliary_arrays")
            auxiliary_records = ([] if auxiliary is None else [auxiliary]) + [
                entry["arrays"] for entry in metadata.get("auxiliary_by_rank", ())]
            auxiliary_paths = [_auxiliary_payload_path(manifest, record) for record in auxiliary_records]
            names = [record if isinstance(record, str) else record["path"]
                     for record in metadata.get("shards", ())]
            portable = metadata.get("portable_state")
            if portable:
                names.append(portable["path"])
            names.extend(payload.name for payload in auxiliary_paths)
            # Preflight the entire deletion set: a bad late entry must not
            # remove an earlier valid shard and destroy a recoverable station.
            payloads = [_retention_payload_path(
                manifest, name, generation=metadata.get("generation")) for name in names]
            for payload in dict.fromkeys(payloads):
                if payload.exists():
                    payload.unlink()
            manifest.unlink()
        except Exception as exc:  # pragma: no cover - filesystem failure
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Transient checkpoint removal failed: {error}")
    comm.barrier()


def remove_stateful_checkpoint(
    path,
    *,
    comm,
    expected_schema: str = "agentfem.affine-stateful-checkpoint.v1",
) -> None:
    """Collectively remove one manifest and only its declared state payloads."""

    manifest = _manifest_path(path)
    error = None
    if comm.rank == 0:
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            if metadata.get("schema") != str(expected_schema):
                raise ValueError("Refusing to remove an unrelated checkpoint schema.")
            for key in ("nodal_state", "quadrature_state"):
                record = metadata.get(key)
                if not record:
                    continue
                payload = manifest.parent / str(record["path"])
                if payload.exists():
                    payload.unlink()
            manifest.unlink()
        except Exception as exc:  # pragma: no cover - filesystem failure
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Stateful checkpoint removal failed: {error}")
    comm.barrier()


def remove_serial_checkpoint(path, *, comm, expected_schema: str) -> None:
    """Collectively remove one serial payload and its typed result sidecar."""

    selected = Path(path)
    sidecar = selected.with_suffix(selected.suffix + ".checkpoint.json")
    error = None
    if comm.rank == 0:
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("schema") != str(expected_schema):
                raise ValueError("Refusing to remove an unrelated checkpoint schema.")
            if selected.exists():
                selected.unlink()
            sidecar.unlink()
        except Exception as exc:  # pragma: no cover - filesystem failure
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"Serial checkpoint removal failed: {error}")
    comm.barrier()


def _prune_scheduled_serial_records(records, *, keep_last, comm) -> None:
    """Prune only in-memory scheduled records after a new durable publication.

    Manual archives, restart sources and files from previous processes are not
    discovered or adopted. Removal reuses the schema-checked serial contract.
    """
    if keep_last is None:
        return
    keep_last = _checkpoint_count(keep_last, "keep_last")
    scheduled = [
        record
        for record in records
        if record.metadata.get("role") == "scheduled_checkpoint"
    ]
    for record in scheduled[: -int(keep_last)]:
        if record.portable:
            raise ValueError("Serial retention cannot remove a portable checkpoint.")
        remove_serial_checkpoint(record.path, comm=comm, expected_schema=record.schema)
        records[:] = [item for item in records if item is not record]


def _manifest_path(path) -> Path:
    selected = Path(path)
    text = selected.name
    if text.endswith(".checkpoint.json"):
        return selected
    if selected.suffix:
        selected = selected.with_suffix("")
    return selected.with_name(selected.name + ".checkpoint.json")


def function_partition_identity(function) -> dict[str, object]:
    """Return a JSON-safe identity for one field on one mesh partition."""

    function = fields.unwrap(function)
    V = function.function_space
    index_map = V.dofmap.index_map
    domain = V.mesh
    geometry = np.asarray(domain.geometry.x)
    geometry_map = np.asarray(domain.geometry.dofmaps[0])
    topology = domain.topology
    topology.create_connectivity(topology.dim, 0)
    cell_vertices = topology.connectivity(topology.dim, 0)
    digest = sha256()
    digest.update(geometry.tobytes())
    digest.update(geometry_map.tobytes())
    digest.update(np.asarray(cell_vertices.array).tobytes())
    digest.update(np.asarray(cell_vertices.offsets).tobytes())
    cell_type = str(topology.cell_name())
    digest.update(cell_type.encode("utf-8"))
    identity = {
        "schema": "agentfem.function-partition-identity.v2",
        "element": str(V.ufl_element()),
        "element_identity": _function_element_identity(V),
        "value_shape": list(function.ufl_shape),
        "block_size": int(V.dofmap.index_map_bs),
        "owned_dofs": int(index_map.size_local),
        "global_dofs": int(index_map.size_global),
        "local_range": [int(value) for value in index_map.local_range],
        "array_size": int(function.x.array.size),
        "mesh_topology_dimension": int(domain.topology.dim),
        "mesh_geometry_dimension": int(domain.geometry.dim),
        "mesh_cell_type": cell_type,
        "coordinate_element": _coordinate_element_identity(domain),
        "mesh_partition_hash": digest.hexdigest(),
    }
    identity["partition_sha256"] = _json_fingerprint(identity)
    return identity


def _function_element_identity(space) -> dict[str, object]:
    """Return one JSON-stable, collective solution-element identity."""

    from .elements import describe_element

    return _collective_identity(
        space.mesh.comm,
        lambda: describe_element(space).summary(),
        label="solution element",
    )


def _coordinate_element_identity(domain) -> dict[str, object]:
    """Return one JSON-stable, collective coordinate-element identity."""

    from .mesh.quality import describe_geometry

    return _collective_identity(
        domain.comm,
        lambda: describe_geometry(domain).summary(),
        label="coordinate element",
    )


def _collective_identity(comm, factory, *, label: str) -> dict[str, object]:
    local = None
    error = None
    try:
        local = json.loads(json.dumps(factory(), sort_keys=True))
    except Exception as exc:  # pragma: no cover - malformed distributed input
        error = f"{type(exc).__name__}: {exc}"
    errors = tuple(comm.allgather(error))
    if any(item is not None for item in errors):
        reason = next(item for item in errors if item is not None)
        raise RuntimeError(f"Cannot identify checkpoint {label}: {reason}")
    identities = tuple(comm.allgather(local))
    if any(item != identities[0] for item in identities[1:]):
        raise RuntimeError(f"Checkpoint {label} differs across MPI ranks.")
    return identities[0]


def _json_fingerprint(value) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def _legacy_function_partition_identity(function) -> dict[str, object]:
    """Reproduce the geometry-only identity written by checkpoint schema v1."""

    function = fields.unwrap(function)
    V = function.function_space
    index_map = V.dofmap.index_map
    domain = V.mesh
    digest = sha256()
    digest.update(np.asarray(domain.geometry.x).tobytes())
    digest.update(np.asarray(domain.geometry.dofmaps[0]).tobytes())
    return {
        "element": str(V.ufl_element()),
        "value_shape": list(function.ufl_shape),
        "block_size": int(V.dofmap.index_map_bs),
        "owned_dofs": int(index_map.size_local),
        "global_dofs": int(index_map.size_global),
        "local_range": [int(value) for value in index_map.local_range],
        "array_size": int(function.x.array.size),
        "mesh_topology_dimension": int(domain.topology.dim),
        "mesh_geometry_dimension": int(domain.geometry.dim),
        "mesh_partition_hash": digest.hexdigest(),
    }


def atomic_savez(path, **arrays) -> Path:
    """Atomically publish one NumPy archive in its destination directory."""
    return _publish_savez(path, arrays, overwrite=True)


def _atomic_savez_exclusive(path, **arrays) -> Path:
    """Publish a fresh archive without overwriting even a racing writer."""
    return _publish_savez(path, arrays, overwrite=False)


def _publish_savez(path, arrays, *, overwrite) -> Path:

    selected = Path(path)
    selected.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=selected.parent,
            prefix=f".{selected.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            temporary.replace(selected)
        else:
            # The closed/fsynced temporary is on the same filesystem. link()
            # publishes the complete file and atomically refuses an existing
            # destination; exists()+replace() would have an overwrite race.
            os.link(temporary, selected)
            temporary.unlink()
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return selected


def atomic_write_text(path, content: str) -> Path:
    """Atomically publish UTF-8 text in its destination directory."""

    from ._atomic_text import atomic_write_text as publish

    return publish(path, content)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _software_version() -> str:
    from . import __version__

    return str(__version__)


def _safe_name(value: str) -> str:
    selected = "".join(
        character if character.isalnum() or character in {"-", "_"} else "-"
        for character in str(value).strip()
    ).strip("-")
    return selected or "step"


def _raise_collective_checkpoint_error(comm, action: str, local_error) -> None:
    errors = comm.allgather(local_error)
    failures = [
        f"rank {rank}: {error}"
        for rank, error in enumerate(errors)
        if error is not None
    ]
    if failures:
        raise RuntimeError(
            f"Transient checkpoint could not {action}; " + "; ".join(failures)
        )


__all__ = [
    "CheckpointCapabilities",
    "CheckpointPolicy",
    "HARMONIC_SWEEP_CHECKPOINT_SCHEMA",
    "TRANSIENT_CHECKPOINT_SCHEMA",
    "atomic_savez",
    "atomic_write_text",
    "capabilities_of",
    "function_partition_identity",
    "function_portable_identity",
    "mesh_portable_identity",
    "every",
    "preflight_contract",
    "load_harmonic_sweep_checkpoint",
    "load_transient_checkpoint",
    "remove_harmonic_sweep_checkpoint",
    "remove_serial_checkpoint",
    "remove_stateful_checkpoint",
    "save_transient_checkpoint",
    "save_harmonic_sweep_checkpoint",
    "validate_policy_argument",
    "validate_policy",
]
