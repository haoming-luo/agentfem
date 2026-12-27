# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Instance-local swept interval proof; unresolved paths use core reference."""
import ctypes
from ._native_library import load_library
import numpy as np

def hierarchy(vertices):
    left, right, facet = ([], [], [])
    centers = vertices.mean(axis=1)

    def add(ids):
        node = len(facet)
        left.append(-1)
        right.append(-1)
        facet.append(-1)
        if len(ids) == 1:
            facet[node] = int(ids[0])
        else:
            axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
            ids = ids[np.argsort(centers[ids, axis], kind='stable')]
            middle = len(ids) // 2
            left[node], right[node] = (add(ids[:middle]), add(ids[middle:]))
        return node
    add(np.arange(len(vertices)))
    return tuple((np.asarray(a, dtype=np.int64) for a in (left, right, facet)))

def make_swept():
    library = load_library()
    function = library.swept_candidates
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    integer = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    function.argtypes = [ctypes.c_int64] * 3 + [integer] * 3 + [real] * 6 + [integer] * 2
    function.restype = ctypes.c_int64
    indexed = getattr(library, 'swept_indexed_candidates', None)
    if indexed is not None:
        indexed.argtypes = [ctypes.c_int64, integer] + function.argtypes
        indexed.restype = ctypes.c_int64
    reuse = getattr(library, 'swept_prepared_candidates', None)
    if indexed is not None and reuse is not None:
        reuse.argtypes, reuse.restype = indexed.argtypes, indexed.restype
    cache = {}
    # One optional handoff from the exterior test to the crossing test.
    # The facet object belongs to a tree keyed by the full ordered topology.
    recent = None

    def prepare(old, new, cells, start, end):
        raw = [np.asarray(a) for a in (old, new, start, end)]
        indices = np.asarray(cells)
        if any((np.iscomplexobj(a) or not np.isfinite(a).all() for a in raw)) or raw[0].ndim != 2 or raw[0].shape[1:] != (3,) or (raw[1].shape != raw[0].shape) or (raw[2].ndim != 2) or (raw[2].shape[1:] != (3,)) or (raw[3].shape != raw[2].shape) or (indices.ndim != 2) or (indices.shape[1:] != (4,)) or (indices.dtype.kind not in 'iu') or (not len(indices)) or np.any(indices < 0) or np.any(indices >= len(raw[0])):
            return None
        # Freeze connectivity once for both the tree key and native read.
        packed = np.ascontiguousarray(indices, dtype=np.int64).tobytes()
        ids = np.frombuffer(packed, dtype=np.int64).reshape(indices.shape)
        key = (ids.shape, packed)
        if key not in cache:
            cache.clear()
            cache[key] = hierarchy(np.asarray(raw[0][ids], dtype=float))
        return raw, ids, cache[key]

    def separated(old, new, cells, start, end, reference):
        nonlocal recent
        previous, recent = recent, None
        prepared = prepare(old, new, cells, start, end)
        if prepared is None:
            return reference(old, new, cells, start, end)
        raw, ids, (left, right, facet) = prepared
        if indexed is None:  # Older compiled library with the packed ABI.
            kernel, prefix = function, ()
            x0, x1 = (np.ascontiguousarray(v[ids], dtype=float) for v in raw[:2])
        else:
            kernel, prefix = indexed, (len(raw[0]), ids)
            x0, x1 = (np.require(v, dtype=float, requirements=['C', 'A']) for v in raw[:2])
        a, b = (np.require(v, dtype=float, requirements=['C', 'A']) for v in raw[2:])
        nn, capacity = (len(facet), max(64, len(a) * 32))
        pairs = np.empty((capacity, 2), dtype=np.int64)
        if (indexed is not None and previous is not None and previous[0] is facet
                and np.array_equal(previous[1], x0) and np.array_equal(previous[2], x1)):
            kernel = reuse
            _, x0, x1, lo, hi = previous
        else:
            lo, hi = np.empty((nn, 3)), np.empty((nn, 3))
        count = kernel(
            *prefix, len(a), nn, capacity, left, right, facet, x0, x1, a, b,
            lo, hi, np.empty(nn, dtype=np.int64), pairs,
        )
        if count < 0 or count > capacity:
            return reference(old, new, cells, start, end)
        result = np.ones(len(a), dtype=bool)
        pending = np.unique(pairs[:count, 0])
        if len(pending):
            if np.any(pending < 0) or np.any(pending >= len(a)):
                raise ValueError('Invalid native swept query identity')
            result[pending] = reference(old, new, cells, a[pending], b[pending])
        return result

    region = getattr(library, "swept_exterior_clearance", None)
    if region is not None:
        region.argtypes = ([ctypes.c_int64, integer] + [ctypes.c_int64]*2 + [integer]*3
                           + [real]*6 + [integer, real, real])
        region.restype = ctypes.c_int64

        def exterior(old, new, cells, start, end, gaps):
            nonlocal recent
            recent = None
            prepared = prepare(old, new, cells, start, end)
            if prepared is None:
                return None
            raw, ids, (left, right, facet) = prepared
            gaps = np.asarray(gaps)
            if (gaps.shape != (len(start),) or gaps.dtype != np.float64
                    or not np.isfinite(gaps).all() or np.any(gaps <= 0)):
                return None
            if any(a.dtype != np.float64 for a in raw):
                return None
            arrays = [np.require(v, dtype=float, requirements=['C', 'A']) for v in raw]
            nn = len(facet)
            lower = np.empty(len(start))
            lo, hi = np.empty((nn, 3)), np.empty((nn, 3))
            if reuse is not None:
                # Retain detached endpoints. The caller can move the same
                # arrays in-place during a retry or a subsequent increment.
                arrays[:2] = [a.copy() for a in arrays[:2]]
            code = region(len(old), ids, len(start), nn, left, right, facet, *arrays,
                          lo, hi, np.empty(nn, dtype=np.int64),
                          np.require(gaps, requirements=['C', 'A']), lower)
            if code != 0 or not np.isfinite(lower).all():
                return None
            if reuse is not None:
                recent = facet, *arrays[:2], lo, hi
            return lower

        separated._exterior_clearance = exterior
    return separated
