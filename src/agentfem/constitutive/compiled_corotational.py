# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reviewed optional native polar-path response with per-point exact repair."""
import ctypes
import numpy as np
from ._corotational import CorotationalIncrement, _polar_path
from .native_build import NativeLibraryBundle

_MATRICES_PER_LANE = 192


class CompiledCorotationalIncrement:
    """Bind an explicitly built polar_increment C ABI, keeping its library alive.

    The supplied bundle is trusted native code. Bundled polar_series/polar_wider
    sources use the same linear-right-stretch path as polar_strain_increment;
    only their fast-path admission radii differ. Rejected points take the
    reference path, not an approximate or zero increment. This neither chooses
    a VUMAT strain convention nor establishes whole-path stability.
    """
    def __init__(self, bundle, target):
        if not isinstance(bundle, NativeLibraryBundle):
            raise TypeError("Expected a reviewed NativeLibraryBundle")
        self._library = ctypes.CDLL(str(bundle.library(target)))
        self._function = self._library.polar_increment
        array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags="C_CONTIGUOUS")
        self._function.argtypes = [ctypes.c_int] + [array] * 5 + [
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")]
        self._function.restype = None
        self._lanes = 1
        self._pool = None

    @classmethod
    def _for_workers(cls, bundle, target, workers):
        if type(workers) is not int or workers < 1:
            raise ValueError("Expected a positive worker count")
        increment = cls(bundle, target)
        # Small spectral batches saturate before the full material team.
        increment._lanes = min(workers, 4)
        return increment

    def _decompose(self, function, matrices):
        """Split only the independent 3x3 problems of an exact repair.

        Keep the caller as one lane; only detached matrices enter the
        spectral workers, never a material callback, solver or MPI call.
        """
        lanes = min(self._lanes, len(matrices) // _MATRICES_PER_LANE)
        if lanes < 2:
            return function(matrices)
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self._lanes - 1, thread_name_prefix="agentfem-polar")
        n = len(matrices)
        futures = []
        try:
            for i in range(1, lanes):
                futures.append(self._pool.submit(function, matrices[i*n//lanes:(i+1)*n//lanes]))
            parts = [function(matrices[:n//lanes])]
            parts.extend(job.result() for job in futures)
        except BaseException:
            self.close()
            raise
        return tuple(np.concatenate(rows) for rows in zip(*parts, strict=True))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __call__(self, old, new):
        if np.iscomplexobj(old) or np.iscomplexobj(new) or np.ma.isMaskedArray(old) or np.ma.isMaskedArray(new):
            raise ValueError("Expected real unmasked deformation gradients")
        old, new = (np.ascontiguousarray(x, dtype=float) for x in (old, new))
        if old.ndim != 3 or old.shape[1:] != (3, 3) or new.shape != old.shape:
            raise ValueError("Expected matching (points,3,3) gradients")
        if len(old) > np.iinfo(np.int32).max or not np.isfinite(old).all() or not np.isfinite(new).all():
            raise ValueError("Nonfinite gradient or batch beyond compiled ABI")
        strain, r0, r1 = (np.empty_like(old) for _ in range(3))
        status = np.empty(len(old), dtype=np.int32)
        self._function(len(old), old, new, strain, r0, r1, status)
        rejected = status != 0
        if np.any(rejected):
            repair = _polar_path(old[rejected], new[rejected], split=self._decompose)
            strain[rejected] = repair.strain_increment
            r0[rejected], r1[rejected] = repair.frame_old, repair.frame_new
        for array in (strain, r0, r1):
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite native corotational response")
            array.setflags(write=False)
        return CorotationalIncrement(strain, r0, r1)
