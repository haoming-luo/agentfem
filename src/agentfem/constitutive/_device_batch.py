# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-state, bounded FP64 tensor workspace. No global device or history owner."""

import numpy as np


def _same(a, b):
    # Distinguish even signed zeros. Shape and FP64 dtype are checked on entry.
    return np.array_equal(a.view(np.uint64), b.view(np.uint64))


def _contiguous(field):
    # A reversed final tile with one entry can be C-contiguous in NumPy
    # and still have a negative stride, which torch.from_numpy rejects.
    return field.copy() if min(field.strides) < 0 else np.ascontiguousarray(field)


class DeviceBatch:
    """Stream input tiles, retain unchanged accepted history, return one block per tile.

    The caller owns the host history. In particular, rollback, restart and direct
    edits can all reuse the same NumPy objects. Check their values before reuse.
    """

    def __init__(self, *, tile=32768, history_bytes=64 << 20):
        if tile < 1 or history_bytes < 0:
            raise ValueError("Expected a positive tile and nonnegative history budget.")
        self.tile = tile
        self.history_bytes = history_bytes
        self._key = None
        self._accepted = None
        self._input = None
        self.stats = dict(allocations=0, history_hits=0, history_uploads=0,
                          streamed_trials=0, input_bytes=0, output_bytes=0, downloads=0,
                          strain_hits=0, strain_uploads=0, history_field_uploads=0)

    def _prepare(self, torch, device, law, constants, x, history, width):
        n = len(x)
        key = (device, law, constants, x.shape, tuple(h.shape for h in history), width,
               self.tile, self.history_bytes)
        if self._key == key:
            return
        self._key = self._accepted = self._input = None
        self.constants = self.x = self.history = self.result = None
        size = min(n, self.tile)
        history_size = sum(h.nbytes for h in history)
        self.resident = history_size <= self.history_bytes
        # Reuse only a complete strain already in the staging buffer. Bound
        # the host mirror by the unused history allowance, with no extra VRAM.
        self._retain_input = size == n and history_size + x.nbytes <= self.history_bytes
        length = n if self.resident else size

        def allocate(*shape):
            return torch.empty(shape, device=device, dtype=torch.float64)

        self.constants = tuple(torch.as_tensor(a, device=device) for a in constants(law))
        self.x = allocate(size, *x.shape[1:])
        self.history = tuple(allocate(length, *h.shape[1:]) for h in history)
        self.result = allocate(size, width)
        self.stats["allocations"] += 1
        self._key = key

    def _upload(self, torch, dest, source):
        for buffer, field in zip(dest, source, strict=True):
            buffer.copy_(torch.from_numpy(_contiguous(field)))
            self.stats["input_bytes"] += field.nbytes
            self.stats["history_field_uploads"] += 1
        self.stats["history_uploads"] += 1

    def _refresh(self, torch, history):
        previous = self._accepted
        if previous is None:
            self._upload(torch, self.history, history)
            self._accepted = tuple(h.copy() for h in history)
            return
        changed = [i for i, (old, h) in enumerate(zip(previous, history, strict=True))
                   if not _same(old, h)]
        if not changed:
            self.stats["history_hits"] += 1
            return
        # Invalidate before modifying any device or host field. A retry
        # after a partial transfer must refresh the entire accepted state.
        self._accepted = None
        self._upload(torch, tuple(self.history[i] for i in changed),
                     tuple(history[i] for i in changed))
        for i in changed:
            np.copyto(previous[i], history[i])
        self._accepted = previous

    def _stage(self, torch, field):
        previous = self._input
        if previous is not None and _same(previous, field):
            self.stats["strain_hits"] += 1
            return
        self._input = None
        self.x[:len(field)].copy_(torch.from_numpy(_contiguous(field)))
        self.stats["strain_uploads"] += 1
        self.stats["input_bytes"] += field.nbytes
        if self._retain_input:
            if previous is None:
                previous = field.copy()
            else:
                np.copyto(previous, field)
            self._input = previous

    def evaluate(self, torch, device, law, constants, kernel, x, history, width, *, check=None):
        if any(len(a) != len(x) or a.dtype != np.float64 for a in (x, *history)):
            raise ValueError("Expected matching FP64 device batch inputs.")
        self._prepare(torch, device, law, constants, x, history, width)
        if not self.resident:
            self.stats["streamed_trials"] += 1
        else:
            self._refresh(torch, history)

        # Caller owns the returned data even after a failed subsequent trial.
        host = np.empty((len(x), width))
        for start in range(0, len(x), self.tile):
            part = slice(start, start + self.tile)
            field = x[part]
            count = len(field)
            self._stage(torch, field)
            block = part if self.resident else slice(0, count)
            previous = tuple(h[block] for h in self.history)
            if not self.resident:
                self._upload(torch, previous, (h[part] for h in history))
            output = self.result[:count]
            kernel(torch, self.constants, law, self.x[:count], previous, output)
            # Blocking copy is the boundary for publication, timing and reuse.
            torch.from_numpy(host[part]).copy_(output)
            self.stats["output_bytes"] += host[part].nbytes
            self.stats["downloads"] += 1
            # Validate each transfer in bounded, contiguous chunks before the
            # next tile overwrites staging. The host result remains private.
            for offset in range(0, count, 8192):
                rows = host[part][offset:offset+8192]
                if not np.isfinite(rows).all():
                    raise FloatingPointError("Invalid material batch result.")
                if check is not None:
                    check(rows)
        return host
