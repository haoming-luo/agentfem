# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse batched traversal of the existing triangle BVH for unique closest features."""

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


def _join(batches):
    """Keep the original point order and the per-point search counters."""
    from itertools import chain
    from dataclasses import fields
    from .search import _TriangleCandidateBatch

    def collect(name):
        parts = [getattr(batch, name) for batch in batches]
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
    margin = surface.ambiguity_tolerance + 4*surface.tolerance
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
                small < large and np.linalg.norm(closest[i] - closest[j]) > margin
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
    start = groups[0][0]
    return (start, groups[-1][1],
            np.concatenate([rows + (offset-start) for offset, _, rows, _ in groups]),
            np.concatenate([facets for _, _, _, facets in groups]))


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
        if motion_window:
            # A cost heuristic only; the actual motion determines validity.
            tri = tree._triangle_points
            self._radius = .10*float(np.median(np.linalg.norm(tri[:, 1]-tri[:, 0], axis=1)))

    def query(self, x, *, leave_rim=False):
        if self._window is not None:
            reference, groups = self._window
            if reference.shape == x.shape and np.all(np.linalg.norm(x-reference, axis=1) <= self._radius):
                return _join([self._project(x[start:stop], rows, facets,
                                            np.zeros(stop-start, dtype=int), leave_rim)
                              for start, stop, rows, facets in groups])
        self._window = None
        groups = [] if self._radius else None
        result = self._search(x, leave_rim, groups, 0)
        if groups and sum(end-start for start, end, _, _ in groups) == len(x):
            self._window = x.copy(), list(_compact(groups))
        return result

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
                    return tree._candidate_evidence(x, None, require_same_normal=False)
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
        tree = self.tree
        s = tree.surface
        count, tol = len(x), s.ambiguity_tolerance
        closest, bary = _closest(x[rows], tree._triangle_points[facets])
        d2 = _dot(x[rows] - closest, x[rows] - closest)
        best = np.full(count, np.inf)
        np.minimum.at(best, rows, d2)
        if not np.all(np.isfinite(best)):
            return tree._candidate_evidence(x, None, require_same_normal=False)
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
        return _TriangleCandidateBatch(
            closest[selected],
            s.facet_normals[facets[selected]],
            d2[selected],
            np.ones(count, bool),
            ambiguous,
            ids[selected],
            bary[selected],
            tuple(visited),
            tuple(np.bincount(rows, minlength=count)),
        )
