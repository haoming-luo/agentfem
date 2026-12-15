# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Instance-local native convex enclosure traversal, no global installation."""
import ctypes
from ._native_library import load_library
import numpy as np


def _packed(a, shape):
    return (isinstance(a, np.ndarray) and a.shape == shape and a.dtype == np.float64
            and a.flags.c_contiguous and a.flags.aligned)


def _path_arithmetic():
    # Native operations do not issue NumPy exceptions or user callbacks.
    modes = np.geterr()
    return modes["under"] == "ignore" and all(m in ("ignore", "warn") for m in modes.values())


def _bind_path_kernels(library, bounds, real):
    motion = getattr(library, "q1_relative_motion", None)
    box = getattr(library, "q1_outside_box", None)
    if motion is None or box is None:
        return
    motion.argtypes = [ctypes.c_int64] * 2 + [real] * 5
    motion.restype = None
    box.argtypes = [ctypes.c_int64, real, real, real, ctypes.c_double, real, real]
    box.restype = None

    def relative_motion(s, p, shift):
        n = len(s)
        if (n < 1024 or not _packed(s, (n, 3)) or not _packed(p, (len(p), 3))
                or not _packed(shift, (3,)) or not np.isfinite(shift).all() or not _path_arithmetic()):
            return None
        travel, scale = np.empty(n), np.empty(n)
        motion(n, len(p), s, p, shift, travel, scale)
        return (travel, scale) if np.isfinite(travel).all() else None

    def outside_box(q, lo, hi, pad, path):
        n = len(q)
        if (n < 1024 or not _packed(q, (n, 3)) or not _packed(lo, (3,))
                or not _packed(hi, (3,)) or not _packed(path, (n,))
                or not np.isfinite(pad) or not _path_arithmetic()):
            return None
        lower = np.empty(n)
        box(n, q, lo, hi, pad, path, lower)
        return lower if np.isfinite(lower).all() else None

    bounds._relative_motion = relative_motion
    bounds._outside_box = outside_box


def _bind_orientation(library, bounds, real, integer):
    flux = getattr(library, "q1_flux_rows", None)
    normal = getattr(library, "q1_normal_rows", None)
    if flux is None or normal is None:
        return
    flux.argtypes = [ctypes.c_int64, real, real, real]
    normal.argtypes = [ctypes.c_int64]*3 + [real, integer, real, integer, real, real, real]
    flux.restype = normal.restype = ctypes.c_int

    def flux_rows(vertices):
        n = len(vertices)
        if n < 512 or not _packed(vertices, (n, 4, 3)) or not _path_arithmetic():
            return None
        dot, scale = np.empty(n), np.empty(n)
        return (dot, scale) if flux(n, vertices, dot, scale) else None

    def normal_rows(vertices, facets, weights, rows):
        n, nq = len(rows), len(facets)
        if (n < 512 or not _packed(vertices, (len(vertices), 4, 3))
                or not _packed(weights, (nq, 4)) or not _path_arithmetic()
                or not all(a.ndim == 1 and a.dtype == np.int64 and
                           a.flags.c_contiguous and a.flags.aligned for a in (facets, rows))):
            return None
        result = np.empty((n, 3)), np.empty(n), np.empty(n)
        return result if normal(len(vertices), nq, n, vertices, facets, weights, rows, *result) else None

    bounds._flux_rows = flux_rows
    bounds._normal_rows = normal_rows


def make_bounds():
    library = load_library()
    function = library.distance_bounds
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    integer = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    function.argtypes = [ctypes.c_int64] * 4 + [real] * 3 + [ctypes.c_double] * 2 + [real] * 2 + [integer] * 3 + [real] * 5 + [integer, real, integer, real]
    function.restype = ctypes.c_int

    def bounds(surface, points, reference, *, refinement_distance=None):
        raw = np.asarray(points)
        targets = np.zeros(len(raw)) if raw.ndim and refinement_distance is None else np.asarray(refinement_distance)
        if raw.ndim != 2 or raw.shape[1:] != (3,) or targets.shape != (len(raw),) or any((np.iscomplexobj(v) or not np.isfinite(v).all() for v in (raw, targets))) or np.any(targets < 0):
            return reference(points, refinement_distance=refinement_distance)
        tree = surface.tree
        nn, nf = (len(tree._facet), len(surface.vertices))
        doubles = lambda *args: [np.ascontiguousarray(v, dtype=float) for v in args]
        integers = lambda *args: [np.ascontiguousarray(v, dtype=np.int64) for v in args]
        output = np.empty(len(raw))
        status = function(len(raw), nn, nf, tree._root, *doubles(raw, targets, surface.vertices), surface.padding, float(np.max(abs(surface.vertices))), *doubles(tree._lower, tree._upper), *integers(tree._left, tree._right, tree._facet), *doubles(surface._bound_lower, surface._bound_upper, surface._bound_normals, surface._slab_lower, surface._slab_upper), np.empty(nn, dtype=np.int64), np.empty(nn), np.empty(nf, dtype=np.int64), output)
        if status:
            return reference(points, refinement_distance=refinement_distance)
        return output
    _bind_path_kernels(library, bounds, real)
    _bind_orientation(library, bounds, real, integer)
    # Keep the optional preparation routine on the installed bounds provider.
    # A custom provider or an older binary still uses the NumPy enclosures.
    prepare = getattr(library, "q1_enclosures", None)
    if prepare is not None:
        prepare.argtypes = [ctypes.c_int64] + [real] * 8
        prepare.restype = ctypes.c_int

        def enclosures(x):
            if x.ndim != 3 or x.shape[1:] != (4, 3) or not len(x):
                return None
            n = len(x)
            out = (np.empty(n), np.empty(n), np.empty((n, 3)), np.empty((n, 3)),
                   np.empty((n, 5, 3)), np.empty((n, 5)), np.empty((n, 5)))
            if prepare(n, np.require(x, dtype=float, requirements=("C", "A")), *out):
                return out
            return None

        bounds._prepare_enclosures = enclosures
    refit = getattr(library, "q1_refit_boxes", None)
    if refit is not None:
        refit.argtypes = [ctypes.c_int64, ctypes.c_int64, real, integer, integer, integer, real, real]
        refit.restype = ctypes.c_int

        def refit_boxes(tree, points, lower, upper):
            n = len(tree._facet)
            ids = tree._left, tree._right, tree._facet
            if (points.shape != (len(tree.surface.triangles), 3, 3)
                    or lower.shape != (n, 3) or upper.shape != (n, 3)
                    or any(a.shape != (n,) for a in ids)
                    or not all(a.flags.c_contiguous and a.flags.aligned
                               for a in (*ids, points, lower, upper))):
                return False
            return bool(refit(n, len(points), points, *ids, lower, upper))

        bounds._refit_boxes = refit_boxes
    return bounds
