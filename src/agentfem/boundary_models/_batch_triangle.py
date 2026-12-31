# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse batched traversal of the existing triangle BVH for unique closest features."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .search import _TriangleCandidateBatch
from ._triangle_arrays import dot as _dot, plane_projection


def _closest(x, triangles):
    """Project onto the plane if interior, otherwise minimize on the three edges."""
    bary, _, _ = plane_projection(np, x, triangles)
    a, b, c = triangles.transpose(1, 0, 2)
    nearest = a + bary[:, 1:2] * (b - a) + bary[:, 2:3] * (c - a)
    outside = np.flatnonzero(bary.min(axis=1) < 0.0)
    if len(outside):
        y = x[outside]
        tri = triangles[outside]
        best = np.full(len(y), np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            u = tri[:, i]
            edge = tri[:, j] - u
            t = np.clip(_dot(y - u, edge) / _dot(edge, edge), 0.0, 1.0)
            q = u + t[:, None] * edge
            dist = _dot(y - q, y - q)
            improve = dist < best
            selected = outside[improve]
            nearest[selected] = q[improve]
            bary[selected] = 0.0
            bary[selected, i] = 1.0 - t[improve]
            bary[selected, j] = t[improve]
            best[improve] = dist[improve]
    return nearest, bary


@lru_cache(maxsize=1)
def _paired_kernel():
    """Use native arithmetic only when its dot reduction agrees with NumPy.

    SIMD implementations of einsum can differ in both reduction order and
    contraction. Keep the reference path on unknown combinations.
    """
    try:
        from .._hex_native import _triangle_pairs
    except ImportError:
        return None
    rng = np.random.default_rng(828)
    x = rng.normal(size=(128, 3))
    tri = rng.normal(size=(len(x), 3, 3))
    rows = np.arange(len(x), dtype=np.int64)
    q, bary = _closest(x, tri)
    expected = np.column_stack((q, bary, _dot(x-q, x-q)))
    for order in range(3):
        data = _triangle_pairs(x, tri, rows, rows, order)
        if np.array_equal(np.frombuffer(data), expected.ravel()):
            return _triangle_pairs, order
    return None


def _pairs(x, tri, rows, facets):
    kernel = _paired_kernel()
    if (kernel is not None and x.dtype == tri.dtype == np.float64
            and all(a.flags.c_contiguous and a.flags.aligned for a in (x, tri, rows, facets))
            and rows.dtype == facets.dtype == np.int64):
        project, order = kernel
        data = np.frombuffer(project(x, tri, rows, facets, order)).reshape(-1, 7)
        return data[:, :3], data[:, 3:6], data[:, 6]
    points = x[rows]
    q, bary = _closest(points, tri[facets])
    return q, bary, _dot(points-q, points-q)


def _join(batches):
    """Keep the original point order and the per-point search counters."""
    if len(batches) == 1:
        return batches[0]
    from itertools import chain
    from dataclasses import fields
    from .search import _TriangleCandidateBatch

    def collect(name):
        parts = [getattr(batch, name) for batch in batches]
        if any(part is None for part in parts):
            return None
        return tuple(chain.from_iterable(parts)) if isinstance(parts[0], tuple) else np.concatenate(parts)

    return _TriangleCandidateBatch(**{f.name: collect(f.name) for f in fields(_TriangleCandidateBatch)})


def _resolve_seams(surface, tied, rows, facets, bary, closest, count):
    """Discard only a strictly dominated subfeature, never competing faces.

    Squared distances can round to the same value at large gaps. If Q is
    on a subfeature of P's projection simplex, |x-Q|²-|x-P|² = |P-Q|².
    The test also covers an entire vertex fan tied with an incident edge.
    """
    first = np.full(count, len(tied))
    np.minimum.at(first, rows[tied], np.arange(len(tied)))
    delta = closest[tied] - closest[tied[first[rows[tied]]]]
    # Use exactly the distinct-point test below: in the interval between
    # that tolerance and a padded one an incident edge would look like an
    # independent minimum, even though it is a subset of the same triangle.
    margin = surface.ambiguity_tolerance
    suspect = np.unique(rows[tied][_dot(delta, delta) > (margin/2)**2])
    if not len(suspect):
        return tied
    candidates = tied[np.isin(rows[tied], suspect)]
    candidates = candidates[np.argsort(rows[candidates])]
    cuts = np.flatnonzero(np.diff(rows[candidates])) + 1
    remove = []
    for group in np.split(candidates, cuts):
        supports = [set(surface.triangles[facets[i], bary[i] > 0.]) for i in group]
        for i, small in zip(group, supports):
            if len(small) < 3 and any(
                small < large and _dot(closest[i] - closest[j], closest[i] - closest[j]) > margin**2
                for j, large in zip(group, supports)
            ):
                remove.append(i)
    return tied[~np.isin(tied, remove)] if remove else tied


def _motion_limit(d2, delta, radius):
    """Conservative bound for motion by at most R, relative to any witness Q.

    P projects x onto a convex set (box or triangle), Q lies on the mesh.
    At x+u the squared distance to that set minus the squared distance to Q
    is at least |x-P|²-|x-Q|²-2R|P-Q|-R². Unlike a distance-only bound this
    stays tight for a fine mesh separated from x by a large normal gap.
    """
    return d2 + radius * (2*np.sqrt(_dot(delta, delta)) + radius)


def _compact(groups):
    """Group sparse leaves into bounded batches without splitting a point."""
    first = 0
    size = 0
    for i, (_, _, rows, _) in enumerate(groups):
        if size and size + len(rows) > 65536:
            yield _combine(groups[first:i])
            first, size = i, 0
        size += len(rows)
    yield _combine(groups[first:])


def _combine(groups):
    start, stop = groups[0][0], groups[-1][1]
    rows = np.concatenate([rows + (offset-start) for offset, _, rows, _ in groups])
    facets = np.concatenate([facets for _, _, _, facets in groups])
    # The native tree walks whole points in order. The breadth-first tree
    # interleaves points: preserve its original per-point seam ordering.
    if np.any(rows[1:] < rows[:-1]):
        facets = facets[np.argsort(rows, kind="stable")]
    counts = np.bincount(rows, minlength=stop-start)
    offsets = np.empty(len(counts)+1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return start, stop, offsets, facets, tuple(counts.tolist())


class FeatureSearch:
    """A vertex bounds distance from above. Prune only by exact tree boxes.

    Subdivide queries, never a query's facets. An optional motion window
    stores only indices, never tractions, normals or projections.
    """

    def __init__(self, tree, *, motion_window=False):
        self.tree = tree
        s = tree.surface
        self.rim_vertices = np.zeros(len(s.vertices), bool)
        faces, opposite = np.nonzero(s.edge_neighbors < 0)
        for j in (1, 2):
            self.rim_vertices[s.triangles[faces, (opposite + j) % 3]] = True
        self.vertices = cKDTree(s.vertices[np.unique(s.triangles)])
        self._radius = 0.
        self._window = None
        self._counts = dict(queries=0, points=0, cached_queries=0, window_builds=0,
                            scalar_points=0, peak_batch_pairs=0, elapsed_s=0.)
        if motion_window:
            # A cost heuristic only; the actual motion determines validity.
            tri = tree._triangle_points
            self._radius = .10*float(np.median(np.linalg.norm(tri[:, 1]-tri[:, 0], axis=1)))

    def query(self, x, *, leave_rim=False):
        started = perf_counter()
        self._counts["queries"] += 1
        self._counts["points"] += len(x)
        try:
            return self._query(x, leave_rim)
        finally:
            self._counts["elapsed_s"] += perf_counter() - started

    def diagnostics(self):
        """Search work since construction, including preflights and rejected trials."""
        return self._counts.copy()

    def _scalar(self, x):
        self._counts["scalar_points"] += len(x)
        return self.tree._candidate_evidence(x, None, require_same_normal=False)

    def _query(self, x, leave_rim):
        if self._window is not None:
            reference, groups = self._window
            if reference.shape == x.shape and np.all(np.linalg.norm(x-reference, axis=1) <= self._radius):
                self._counts["cached_queries"] += 1
                return _join([self._cached(x[start:stop], offsets, facets, counts, leave_rim)
                              for start, stop, offsets, facets, counts in groups])
        self._window = None
        groups = [] if self._radius else None
        result = self._search(x, leave_rim, groups, 0)
        if groups and sum(end-start for start, end, _, _ in groups) == len(x):
            self._window = x.copy(), list(_compact(groups))
            self._counts["window_builds"] += 1
        return result

    def _cached(self, x, offsets, facets, counts, leave_rim):
        """Reuse candidate indices and counts, never a previous projection."""
        kernel = _paired_kernel()
        if kernel and x.dtype == np.float64 and x.flags.c_contiguous and x.flags.aligned:
            from .. import _hex_native

            project = getattr(_hex_native, "_triangle_window", None)
            if project is not None:
                s = self.tree.surface
                tol = s.ambiguity_tolerance
                data = project(x, self.tree._triangle_points, offsets, facets, s.facet_ids,
                               kernel[1], tol**2, (tol/2)**2)
                if data is not None:
                    self._counts["peak_batch_pairs"] = max(self._counts["peak_batch_pairs"], len(facets))
                    n = len(x)
                    slots = np.frombuffer(data, dtype=np.int64, offset=56*n)
                    return _TriangleCandidateBatch(
                        np.frombuffer(data, count=3*n).reshape(n, 3),
                        s.facet_normals[slots],
                        np.frombuffer(data, count=n, offset=48*n),
                        np.ones(n, bool), np.zeros(n, bool), s.facet_ids[slots],
                        np.frombuffer(data, count=3*n, offset=24*n).reshape(n, 3),
                        (0,) * n, counts, slots,
                    )
        # Retain topology-aware ambiguity, seam and rim policy on all ties
        # between distinct points, and the original portable arithmetic.
        rows = np.repeat(np.arange(len(x), dtype=np.int64), np.diff(offsets))
        return self._project(x, rows, facets, np.zeros(len(x), dtype=int), leave_rim)

    def _bounded_search(self, x, witness, limit, leave_rim, groups, start):
        """Walk the existing BVH, flush only whole rows within the pair budget."""
        try:
            from .._hex_native import _triangle_boxes
        except ImportError:
            return None
        kernel, tree = _paired_kernel(), self.tree
        if kernel is None or x.dtype != np.float64 or not x.flags.c_contiguous or not x.flags.aligned:
            return None
        if not hasattr(self, "_children"):
            self._children = np.column_stack((tree._left, tree._right, tree._facet))
        batches, first = [], 0
        while first < len(x):
            count, pairs, buf = _triangle_boxes(x[first:], witness[first:], limit[first:],
                tree._lower, tree._upper, self._children, tree._root, self._radius, kernel[1])
            if count == 0:
                batches.append(self._scalar(x[first:first+1]))
                first += 1
                continue
            rows, facets, visited = np.frombuffer(buf, dtype=np.int64).reshape(3, -1)
            batches.append(self._project(x[first:first+count], rows[:pairs], facets[:pairs],
                                         visited[:count], leave_rim, groups, start+first))
            first += count
        return _join(batches)

    def _search(self, x, leave_rim, groups, start):
        tree = self.tree
        s = tree.surface
        tol = s.ambiguity_tolerance
        count = len(x)
        if not count:
            from .search import _empty_candidate_batch

            return _empty_candidate_batch(0)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite triangle search coordinates.")
        distances, indices = self.vertices.query(x)
        padding = 64 * np.finfo(float).eps * np.maximum(distances, s.scale)
        limit = (np.hypot(distances, tol) + padding)**2
        vertex = self.vertices.data[indices]
        if count >= 128:
            result = self._bounded_search(x, vertex, limit, leave_rim, groups, start)
            if result is not None:
                return result
        query = np.arange(count)
        node = np.full(count, tree._root)
        visited = np.zeros(count, dtype=int)
        leaves = []
        total = 0
        while len(node):
            box = np.clip(x[query], tree._lower[node], tree._upper[node])
            delta = box - x[query]
            bound = limit[query]
            if self._radius:
                bound = _motion_limit(bound, box-vertex[query], self._radius)
            keep = _dot(delta, delta) <= bound
            query, node = query[keep], node[keep]
            visited += np.bincount(query, minlength=count)
            leaf = tree._facet[node] >= 0
            if leaf.any():
                leaves.append((query[leaf], tree._facet[node[leaf]]))
                total += int(leaf.sum())
            parent = node[~leaf]
            if total + 2 * len(parent) > 65536:
                if count == 1:
                    return self._scalar(x)
                # Far points can intersect many boxes even on a regular mesh.
                # Keep the vectorized exact projection and bound temporary
                # storage instead of switching every point to Python.
                width = max(1, count // 4)
                return _join([self._search(x[i:i+width], leave_rim, groups, start+i)
                              for i in range(0, count, width)])
            node = np.concatenate((tree._left[parent], tree._right[parent]))
            query = np.tile(query[~leaf], 2)
        rows, facets = (np.concatenate(items) for items in zip(*leaves))
        return self._project(x, rows, facets, visited, leave_rim, groups, start)

    def _project(self, x, rows, facets, visited, leave_rim, groups=None, start=0):
        self._counts["peak_batch_pairs"] = max(self._counts["peak_batch_pairs"], len(rows))
        tree = self.tree
        s = tree.surface
        count, tol = len(x), s.ambiguity_tolerance
        closest, bary, d2 = _pairs(x, tree._triangle_points, rows, facets)
        best = np.full(count, np.inf)
        np.minimum.at(best, rows, d2)
        if not np.all(np.isfinite(best)):
            return self._scalar(x)
        if groups is not None:
            winners = np.flatnonzero(d2 == best[rows])
            witness = np.empty_like(x, dtype=float)
            witness[rows[winners]] = closest[winners]
            padding = 64*np.finfo(float).eps*np.maximum(np.sqrt(best), s.scale)
            limit = (np.sqrt(best+tol**2) + padding)**2
            take = d2 <= _motion_limit(limit[rows], closest-witness[rows], self._radius)
            if take.sum() <= 64*count:
                groups.append((start, start+count, rows[take], facets[take]))
        tied = np.flatnonzero(d2 <= np.nextafter(best[rows] + tol**2, np.inf))
        if len(tied) > count:
            tied = _resolve_seams(s, tied, rows, facets, bary, closest, count)
        ids = s.facet_ids[facets]
        ordered = tied[np.lexsort((ids[tied], rows[tied]))]
        selected = ordered[np.r_[True, np.diff(rows[ordered]) != 0]]
        ambiguous = np.zeros(count, bool)
        repeated = np.flatnonzero(np.bincount(rows[tied], minlength=count) > 1)
        if len(repeated):
            # Keep scalar tie rules at non-smooth features.
            shift = closest[tied] - closest[selected[rows[tied]]]
            ambiguous[rows[tied][_dot(shift, shift) > tol**2]] = True
            if leave_rim and ambiguous.any():
                # Multiple nearest points entirely on the discarded rim are
                # equivalent only for open tools. Never drop an interior tie.
                boundary = bary[tied] <= s.tolerance / s.scale
                rim = (boundary & (s.edge_neighbors[facets[tied]] < 0)).any(axis=1)
                vertices = s.triangles[facets[tied], bary[tied].argmax(axis=1)]
                rim |= (boundary.sum(axis=1) == 2) & self.rim_vertices[vertices]
                interior = np.bincount(rows[tied][~rim], minlength=count)
                ambiguous &= interior > 0
        slots = facets[selected]
        return _TriangleCandidateBatch(
            closest[selected],
            s.facet_normals[slots],
            d2[selected],
            np.ones(count, bool),
            ambiguous,
            ids[selected],
            bary[selected],
            tuple(visited),
            tuple(np.bincount(rows, minlength=count)),
            slots,
        )
