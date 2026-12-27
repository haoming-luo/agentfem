# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Transactional FP64 window storage. No imports from a solver or material."""

from contextlib import contextmanager
from hashlib import sha256
import numpy as np


def fingerprint(*items):
    """Length-delimited identity of the bound host data, independent of device."""
    digest = sha256()
    for value in items:
        a = np.ascontiguousarray(value)
        if a.dtype.hasobject:
            raise TypeError("Window identities require plain arrays or scalars.")
        digest.update(repr((a.dtype.str, a.shape, a.nbytes)).encode())
        if a.size:
            digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


class Station:
    """One accepted observation. Public arrays are detached and read-only.

    Unobserved fields may use the protected bank and private operator
    outputs until the next commit. Only this station can expose them.
    """

    def __init__(self, fields, pending=None):
        self.fields, self._pending = fields, pending
        for field in fields.values():
            field.setflags(write=False)

    def complete(self, store):
        if self._pending:
            extra = store.read_fields(self._pending)
            for field in extra.values():
                field.setflags(write=False)
            self.fields.update(extra)
            self._pending = None
        return self.fields


class WindowStorage:
    """One device, two fixed banks, a single commit point.

    Count explicit boundary copies, not internal temporaries of array operators.
    Uploaded arrays never alias the original host values. Publication is always
    a deep copy, including on the reference CPU path.
    """

    def __init__(self, device):
        self.device = device
        self.target = None
        self.xp = np
        if device == "cuda":
            from ..dependencies import cuda_torch
            self.xp = cuda_torch("explicit dynamics")
            self.target = self.xp.device("cuda", self.xp.cuda.current_device())
        elif device == "torch-cpu":  # qualification, never the default
            import torch
            self.xp, self.target = torch, torch.device("cpu")
        elif device != "cpu":
            raise ValueError("Expected cpu, torch-cpu or cuda.")
        self.stats = dict(input_bytes=0, output_bytes=0, input_arrays=0,
                          output_arrays=0, committed_windows=0, rejected_windows=0,
                          restored_windows=0, graph_windows=0, acceptance_checks=0,
                          deferred_windows=0, deferred_bytes=0)
        self.completed = 0
        self.dt = None
        self._protected = None
        self._motion = None
        self.stats["motion_allocations"] = 0

    def upload(self, value):
        host = np.array(value, copy=True, order="C")
        result = host if self.xp is np else self.xp.as_tensor(host, device=self.target)
        self._count_input(host)
        return result

    def _count_input(self, host):
        self.stats["input_bytes"] += host.nbytes
        self.stats["input_arrays"] += 1

    def stage_motion(self, host):
        """Consume a private FP64 table. Only the current prefix is advanced.

        Both replay banks read the same scratch space sequentially. It never
        contains accepted fields. Grow on demand, never pad an input transfer.
        """
        if self.xp is np:
            self._count_input(host)
            return host, None
        if (self._motion is None or len(self._motion[0]) < len(host)
                or self._motion[0].shape[1:] != host.shape[1:]):
            table = self.xp.empty(host.shape, device=self.target, dtype=self.xp.float64)
            cursor = self.xp.empty(1, device=self.target, dtype=self.xp.int64)
            self._motion = table, cursor
            self.stats["motion_allocations"] += 1
        table, cursor = self._motion
        table[:len(host)].copy_(self.xp.from_numpy(host))
        cursor.zero_()
        self._count_input(host)
        return table, cursor

    def read(self, value):
        if isinstance(value, np.ndarray):
            host = value.copy()
        elif value.dtype == self.xp.float64:
            # Publish into the final array. A blocking copy is required
            # before the caller can validate or reuse the device bank.
            host = np.empty(tuple(value.shape), dtype=np.float64)
            self.xp.from_numpy(host).copy_(value)
        else:
            host = value.cpu().numpy().copy()
        self.stats["output_bytes"] += host.nbytes
        self.stats["output_arrays"] += 1
        return host

    def read_fields(self, fields, *, immediate=None, deferred=None):
        """Validate every field. Retain private outputs only until the next acceptance."""
        if deferred is None:
            host = {k: self.read(v) for k, v in fields.items()}
        else:
            pending = {k: v for k, v in fields.items() if k not in immediate}
            # Reduce on the active device. No per-field host synchronizations.
            valid = None
            for value in pending.values():
                finite = self.xp.isfinite(value).all()
                valid = finite if valid is None else valid & finite
            if valid is not None and not bool(valid):
                raise FloatingPointError("Nonfinite resident result.")
            host = {k: self.read(fields[k]) for k in immediate}
            deferred.update(pending)
            self.stats["deferred_windows"] += 1
            self.stats["deferred_bytes"] += sum(int(a.nbytes) for a in pending.values())
        if not all(np.isfinite(a).all() for a in host.values()):
            raise FloatingPointError("Nonfinite resident result.")
        return host

    def bind(self, identity, names, initial):
        self.identity = identity
        self.names = tuple(names)
        self.accepted = tuple(initial)
        self.spare = tuple(self.xp.empty_like(v) for v in initial)
        self.stats["bank_arrays"] = 2 * len(self.accepted)
        self.stats["state_bank_bytes"] = sum(int(a.nbytes) for a in self.accepted)

    def _check_device(self):
        if self.device == "cuda" and self.xp.cuda.current_device() != self.target.index:
            raise RuntimeError("Active CUDA device changed. Rebuild the execution plan.")

    def begin(self):
        self._check_device()
        self._stage(self.accepted)
        return self.spare

    def _stage(self, values):
        # Once commit swaps the banks, the spare is the only rollback copy.
        if self.spare is self._protected:
            self.require_idle()
        for target, value in zip(self.spare, values, strict=True):
            if target is not value:
                target[...] = value

    def commit(self, values, count, dt):
        self._stage(values)
        self.accepted, self.spare = self.spare, self.accepted
        self.completed, self.dt = count, dt

    def require_idle(self):
        if self._protected is not None:
            raise RuntimeError("Cannot re-enter an active resident window from an observer.")

    @contextmanager
    def transaction(self):
        """Retain the old bank until one window and its observers succeed."""
        self.require_idle()
        previous = self.accepted, self.spare, self.completed, self.dt
        self._protected = self.accepted
        try:
            yield
        except BaseException:
            if self.accepted is not previous[0]:
                self.stats["committed_windows"] -= 1
                self.stats["rejected_windows"] += 1
            self.accepted, self.spare, self.completed, self.dt = previous
            raise
        finally:
            self._protected = None

    def accepted_fields(self):
        return {k: self.read(a) for k, a in zip(self.names, self.accepted, strict=True)}

    def snapshot(self):
        fields = self.accepted_fields()
        return dict(identity=self.identity, completed=self.completed, dt=self.dt, fields=fields,
                    checksum=fingerprint(self.identity, self.completed, self.dt or 0., *fields.values()))

    def restore(self, snapshot, limit):
        self.require_idle()
        self._check_device()
        if not isinstance(snapshot, dict) or snapshot.get("identity") != self.identity:
            raise ValueError("Incompatible resident model or state layout.")
        count, dt, fields = (snapshot.get(k) for k in ("completed", "dt", "fields"))
        if (type(count) is not int or count < 0 or not isinstance(fields, dict)
                or fields.keys() != set(self.names)
                or (count == 0 and dt is not None)
                or (count and (type(dt) is not float or not 0. < dt < limit))):
            raise ValueError("Invalid resident checkpoint metadata.")
        ordered = tuple(fields[k] for k in self.names)
        for field, ref in zip(ordered, self.accepted, strict=True):
            if (not isinstance(field, np.ndarray) or field.dtype != np.float64
                    or field.shape != ref.shape or not np.isfinite(field).all()):
                raise ValueError("Invalid resident checkpoint array.")
        if fingerprint(self.identity, count, dt or 0., *ordered) != snapshot.get("checksum"):
            raise ValueError("Resident checkpoint checksum mismatch.")
        self.commit((self.upload(a) for a in ordered), count, dt)
        self.stats["restored_windows"] += 1
