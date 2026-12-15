# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Private immutable rollback payloads, not a second authoritative state store.

Live fields remain authoritative. Reuse requires exact current bytes; external
field writes therefore invalidate reuse without relying on a version counter.
Old records stay valid across commits, rollback, and cache replacement.
"""
import numpy as np

try:
    from ._hex_native import _trial_matches
except ImportError:
    _trial_matches = None

try:
    from ._hex_native import _trace_snapshot
except ImportError:
    _trace_snapshot = None


def _trace_values(current, nodes):
    """Detach once; a transaction can reuse the immutable bytes, not the live field."""
    if (_trace_snapshot is not None and len(nodes) >= 1024
            and current.dtype == np.float64 and current.ndim == 2 and current.shape[1] == 3
            and nodes.dtype == np.int64 and nodes.ndim == 1
            and all(a.flags.c_contiguous and a.flags.aligned for a in (current, nodes))):
        return np.frombuffer(_trace_snapshot(current, nodes), float).reshape(-1, 3)
    return np.take(current, nodes, axis=0)


def _same_values(current, saved, nodes=None):
    """Numerical equality for trial guards; rollback still needs _same_bits."""
    if (_trial_matches is not None and saved.size >= 4096
            and all(a.dtype == np.float64 and a.flags.c_contiguous and a.flags.aligned
                    for a in (current, saved))
            and (nodes is None or (
                nodes.dtype == np.int64 and nodes.flags.c_contiguous and nodes.flags.aligned
                and current.ndim == 2 and current.shape[1] == 3
                and nodes.ndim == 1 and saved.shape == (len(nodes), 3)))):
        return _trial_matches(current, saved, nodes)
    return np.array_equal(current if nodes is None else np.take(current, nodes, axis=0), saved)


def _freeze(value):
    value = np.asarray(value)
    if value.dtype.hasobject:
        raise TypeError("Resident field payloads cannot contain Python objects.")
    owner = value
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if isinstance(owner, bytes) and value.flags.c_contiguous:
        offset = value.ctypes.data - np.frombuffer(owner, dtype=np.uint8).ctypes.data
        if offset < 0 or offset + value.nbytes > len(owner):
            raise ValueError("Invalid immutable field storage bounds.")
    else:
        owner, offset = value.tobytes(order="C"), 0
    return np.frombuffer(owner, dtype=value.dtype, count=value.size,
                         offset=offset).reshape(value.shape)


def _same_bits(current, saved):
    if (current.shape != saved.shape or current.dtype != saved.dtype
            or not current.flags.c_contiguous):
        return False
    # Avoid an eight-times-larger bytewise comparison temporary for real64.
    word = np.uint64 if current.nbytes % 8 == 0 else np.uint8
    return np.array_equal(current.reshape(-1).view(word), saved.reshape(-1).view(word))


class ResidentFieldRecords:
    """Bounded current-record cache; no writable alias crosses its boundary."""

    def __init__(self):
        self._records = {}

    def remember(self, name, value):
        self._records[name] = _freeze(value)

    def capture(self, fields):
        result = {}
        records = {}
        for name, function in fields.items():
            current = np.asarray(function.x.array)
            saved = self._records.get(name)
            if saved is None or not _same_bits(current, saved):
                saved = _freeze(current)
            records[name] = saved
            # Fresh metadata, immutable bytes. Caller reshapes cannot corrupt
            # another snapshot or the cache's own shape/dtype metadata.
            result[name] = _freeze(saved)
        self._records = records
        return result
