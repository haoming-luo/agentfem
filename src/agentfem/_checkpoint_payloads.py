# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Inspect checkpoint files without loading numerical libraries or arrays."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from .provenance import _file_digest


@dataclass(frozen=True)
class SavedState:
    """Provider facts only; the project supplies the physical station and name."""
    path: Path
    schema: str
    step_name: str
    coordinate_value: float
    metadata: dict
    portable: bool = False


def validate_file(path, *, expected_size, expected_digest):
    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError("checkpoint shard size does not match its manifest")
    if expected_digest is not None and _file_digest(path) != expected_digest:
        raise ValueError("checkpoint shard checksum does not match its manifest")


def _members(document):
    schema = document.get("schema")
    if schema in ("flat-plastic-shell.spatial.v1", "private-flat-plastic-shell.v1",
                  "private-chart-plastic-shell.v1"):
        yield document["bundle"]["record"]
        yield document["section"]
        if schema == "flat-plastic-shell.spatial.v1":
            pairs = document["spatial_contact"]["pairs"]
            if not pairs:
                raise ValueError("Missing spatial contact checkpoint records")
            for pair in pairs.values():
                yield pair["file"]
        for item in document.get("profile_friction", {}).values():
            yield item["file"]
    elif isinstance(schema, str) and schema.startswith("agentfem.transient-checkpoint."):
        if not re.fullmatch(r"agentfem\.transient-checkpoint\.v[567]", schema):
            raise ValueError("Unsupported transient checkpoint for transfer")
        if len(document["shards"]) != document["rank_count"] or not document["shards"]:
            raise ValueError("Missing rank checkpoint files")
        yield from document["shards"]
        if document.get("portable"):
            yield document["portable_state"]
        if document.get("auxiliary_arrays") is not None:
            yield document["auxiliary_arrays"]
        for entry in document.get("auxiliary_by_rank", []):
            if entry["arrays"] is not None:
                yield entry["arrays"]


def companions(descriptor):
    """Only follow known versioned records from an already verified artifact."""
    document = json.loads(descriptor.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        return {}
    found = {}
    try:
        for item in _members(document):
            name, size, digest = item["path"], item["size"], item["sha256"]
            generation = document.get("generation") or document["bundle"]["generation"]
            if not re.fullmatch("[0-9a-f]{16}", generation):
                raise ValueError("Invalid checkpoint generation")
            prefix = descriptor.name.removesuffix(".json").removesuffix(".checkpoint")
            if (not name.startswith(f"{prefix}.{generation}.") or not name.endswith(".npz")
                    or any(c in name for c in "/\\:") or name in found
                    or type(size) is not int or size < 0 or not re.fullmatch("[0-9a-f]{64}", digest)):
                raise ValueError("Invalid checkpoint payload")
            path = descriptor.parent / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing checkpoint payload")
            validate_file(path, expected_size=size, expected_digest=digest)
            found[name] = digest
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete checkpoint descriptor") from exc
    return found
