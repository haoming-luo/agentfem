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
    """Remove a shared-edge candidate dominated by an interior projection.

    At large gaps the two squared distances can round to the same number.
    For E on the common edge and P inside the adjacent triangle, Pythagoras
    gives |x-E|² - |x-P|² = |E-P|². Compare this small term directly. Keep
    vertex stars, true ties and competing interiors for the usual checks.
    """
    counts = np.bincount(rows[tied], minlength=count)
    doubles = tied[counts[rows[tied]] == 2]
    if not doubles.size:
        return tied
    pairs = doubles[np.argsort(rows[doubles])].reshape(-1, 2)
    boundary = bary[pairs] <= surface.tolerance/surface.scale
    edge = boundary.sum(axis=2) == 1
    interior = ~boundary.any(axis=2)
    where, side = np.nonzero(edge & interior[:, ::-1])
    if not len(where):
        return tied
    a, b = pairs[where, side], pairs[where, 1-side]
    neighbor = surface.edge_neighbors[facets[a], boundary[where, side].argmax(axis=1)]
    margin = surface.ambiguity_tolerance + 4*surface.tolerance
    farther = (neighbor == facets[b]) & (np.linalg.norm(closest[a]-closest[b], axis=1) > margin)
    if not farther.any():
        return tied
    return tied[~np.isin(tied, a[farther])]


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
            self._radius = .01*float(np.median(np.linalg.norm(tri[:, 1]-tri[:, 0], axis=1)))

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
            self._window = x.copy(), groups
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
        distances = self.vertices.query(x)[0]
        padding = 64 * np.finfo(float).eps * np.maximum(distances, s.scale)
        # Both distance to one facet and distance to the nearest are
        # 1-Lipschitz. Keep the full tie band plus 2R for motion within R.
        limit = (np.hypot(distances, tol) + padding + 2*self._radius)**2
        query = np.arange(count)
        node = np.full(count, tree._root)
        visited = np.zeros(count, dtype=int)
        leaves = []
        total = 0
        while len(node):
            delta = np.maximum(0.0, np.maximum(tree._lower[node] - x[query], x[query] - tree._upper[node]))
            keep = _dot(delta, delta) <= limit[query]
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
            radius = 2*self._radius + 64*np.finfo(float).eps*np.maximum(np.sqrt(best), s.scale)
            take = d2 <= ((np.sqrt(best + tol**2) + radius)**2)[rows]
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
