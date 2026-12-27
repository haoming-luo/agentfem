# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Element contractions and stable local-to-global sums for fixed connectivity."""

import numpy as np


def tiny_product(left, right):
    """Batched local A @ B with one reduction per output entry.

    For very small CUDA blocks, avoid dispatching thousands of tiny GEMMs.
    Limit the temporary to 64 entries per element. Keep BLAS for larger
    blocks and for the host. Do not broadcast mismatched element sets.
    """
    if (left.ndim != 3 or right.ndim != 3 or left.shape[0] != right.shape[0]
            or left.shape[2] != right.shape[1]):
        raise ValueError("Expected corresponding batches of compatible element matrices.")
    if max(left.shape[1], left.shape[2], right.shape[2]) > 4 or not getattr(left, "is_cuda", False):
        return left @ right
    return (left[..., :, :, None] * right[..., None, :, :]).sum(axis=-2)


def _node_incidence(nodes, count):
    """Immutable starts and stable cell-local indices for disjoint node sums."""
    flat = nodes.ravel()
    if (not count or flat.size > np.iinfo(np.int32).max
            or flat.min(initial=0) < 0 or flat.max(initial=-1) >= count):
        raise ValueError("Invalid node incidence for explicit assembly.")
    starts = np.empty(count+1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(np.bincount(flat, minlength=count), out=starts[1:])
    order = np.argsort(flat, kind="stable").astype(np.int32)
    return starts.tobytes(), order.tobytes()


class NodalSum:
    """Sort incidence once. All components of a shared node retain local order."""

    def __init__(self, xp, upload, indices, count):
        flat = np.asarray(indices)
        if flat.dtype.kind not in 'iu' or flat.size == 0:
            raise ValueError("Expected integer node indices.")
        starts, entries = _node_incidence(flat.astype(np.int64), count)
        starts = np.frombuffer(starts, np.int32)
        self.entries = upload(np.frombuffer(entries, np.int32).astype(np.int64))
        self.offsets = upload(starts.astype(np.int64))
        self.xp = xp
        if xp is np:
            self.used = np.diff(starts) != 0
            self.first = starts[:-1][self.used]

    def __call__(self, values):
        if values.ndim != 2 or len(values) != len(self.entries):
            raise ValueError("Expected one row per incidence.")
        if self.xp is np:
            result = np.zeros((len(self.used), values.shape[1]), dtype=values.dtype)
            result[self.used] = np.add.reduceat(values.take(self.entries, axis=0), self.first, axis=0)
            return result
        ordered = self.xp.index_select(values, 0, self.entries)
        return self.xp.segment_reduce(ordered, "sum", offsets=self.offsets)
