# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0


"""Small answer intake: the reviewer determines inventory and shape, not the sender."""

import io
import json
import math
from pathlib import Path
import re
import zipfile
import zlib

import numpy as np

from .fields import (
    FIELD_DATASET_SCHEMA,
    FIELD_DATASET_SCHEMA_VERSION,
    ScientificFieldDataset,
)


def _require(ok, message="Malformed field answer exchange."):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    record = dict(pairs)
    _require(len(record) == len(pairs), "Duplicate field answer key.")
    return record


def _json(record):
    return json.dumps(record, allow_nan=False, sort_keys=True)


def _inventory(record, signature, ids, expected):
    _require(isinstance(record, dict))
    _require(record.get("fingerprint") == expected, "Unexpected answer fingerprint.")
    _require(
        record.get("schema") == FIELD_DATASET_SCHEMA
        and record.get("schema_version") == FIELD_DATASET_SCHEMA_VERSION
        and record.get("name") == "field_submission"
    )
    rows = record.get("case_ids")
    _require(
        isinstance(rows, list)
        and len(rows) == len(ids)
        and all(isinstance(v, str) for v in rows)
        and set(rows) == set(ids),
        "Expected the exact public requests.",
    )
    meta = record.get("metadata")
    _require(
        isinstance(meta, dict) and meta.get("signature") == signature.fingerprint,
        "Unexpected answer signature.",
    )
    shapes = {
        f.name: (len(ids), *f.shape) for f in signature.inputs + signature.outputs
    }
    fields = {name: f"fields_{i}" for i, name in enumerate(sorted(shapes))}
    _require(
        record.get("storage")
        == {
            "format": "npz",
            "arrays": "arrays.npz",
            "keys": {
                "fields": fields,
                "coordinates": {},
                "masks": {},
                "parameters": {},
            },
        },
        "Expected only the declared answer fields.",
    )
    return {key + ".npy": (name, shapes[name]) for name, key in fields.items()}


def _array(raw, expected_shape):
    # Numeric arrays written by ScientificFieldDataset use short NPY headers.
    # Do not allocate an array based on a submitted extent.
    stream = io.BytesIO(raw)
    version = np.lib.format.read_magic(stream)
    _require(version == (1, 0), "Expected plain numeric NPY v1 fields.")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    _require(
        shape == expected_shape and dtype.kind in "iufc" and not dtype.hasobject,
        "Unexpected answer shape or dtype.",
    )
    _require(
        len(raw) - stream.tell() == math.prod(expected_shape) * dtype.itemsize,
        "Inconsistent field answer length.",
    )
    return np.frombuffer(raw, dtype=dtype, offset=stream.tell()).reshape(
        expected_shape, order="F" if fortran else "C"
    )


def _read(directory, signature, ids, expected, max_bytes):
    _require(
        not directory.is_symlink()
        and directory.is_dir()
        and {p.name for p in directory.iterdir()} == {"manifest.json", "arrays.npz"},
        "Use a dedicated directory with just manifest.json and arrays.npz.",
    )
    path = directory / "manifest.json"
    archive = directory / "arrays.npz"
    _require(
        all(not f.is_symlink() and f.is_file() for f in (path, archive)),
        "Expected local regular answer files.",
    )
    _require(
        path.stat().st_size + archive.stat().st_size <= max_bytes,
        "On-disk answer exceeds the byte budget.",
    )
    raw = path.read_bytes()
    remaining = max_bytes - len(raw)
    record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    inventory = _inventory(record, signature, ids, expected)
    fields = {}
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        _require(
            len(members) == len(inventory) and set(z.namelist()) == set(inventory),
            "Unexpected or duplicate answer arrays.",
        )
        _require(
            sum(m.file_size for m in members) <= remaining,
            "Expanded answer exceeds the byte budget.",
        )
        for m in members:
            _require(
                m.compress_type in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED)
                and m.orig_filename == m.filename
                and not m.flag_bits & 1
            )
            name, shape = inventory[m.filename]
            fields[name] = _array(z.read(m), shape)
    dataset = ScientificFieldDataset(
        name="field_submission",
        case_ids=tuple(record["case_ids"]),
        fields=fields,
        encodings=signature.inputs + signature.outputs,
        metadata=record["metadata"],
    )
    # Compare the complete canonical declaration, including sizes, field order,
    # physical metadata and digest. No sender-defined paths are opened.
    manifest, _ = dataset._archive()
    _require(
        _json(record) == _json(manifest), "Answer manifest or fingerprint mismatch."
    )
    return dataset


def read_answers(directory, signature, ids, expected, max_bytes):
    _require(
        type(max_bytes) is int and max_bytes > 0, "Require a positive byte budget."
    )
    _require(
        isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
        "Require the dataset fingerprint recorded separately.",
    )
    try:
        return _read(Path(directory), signature, ids, expected, max_bytes)
    except (
        OSError,
        zipfile.BadZipFile,
        EOFError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        zlib.error,
    ) as exc:
        raise ValueError("Cannot read the field answer exchange.") from exc
