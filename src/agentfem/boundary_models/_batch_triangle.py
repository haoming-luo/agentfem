# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Sparse batched traversal of the existing triangle BVH for unique closest features."""

import numpy as np
from scipy.spatial import cKDTree

from .search import _TriangleCandidateBatch


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _closest(x, triangles):
    """Project onto the plane if interior, otherwise minimize on the three edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    den = _dot(n, n)
    v = _dot(np.cross(x - a, ac), n) / den
    w = _dot(np.cross(ab, x - a), n) / den
    bary = np.stack((1.0 - v - w, v, w), axis=1)
    nearest = a + v[:, None] * ab + w[:, None] * ac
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


class FeatureSearch:
    """A vertex bounds distance from above. Prune only by exact tree boxes.

    No candidate is retained across iterates. Revert to the tree's heap walk
    for pathological overlapping boxes rather than growing a dense pair list.
    """

    def __init__(self, tree):
        self.tree = tree
        s = tree.surface
        self.rim_vertices = np.zeros(len(s.vertices), bool)
        faces, opposite = np.nonzero(s.edge_neighbors < 0)
        for j in (1, 2):
            self.rim_vertices[s.triangles[faces, (opposite + j) % 3]] = True
        self.vertices = cKDTree(s.vertices[np.unique(s.triangles)])

    def query(self, x, *, leave_rim=False):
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
        limit = (distances + padding) ** 2 + tol**2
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
            if total + 2 * len(parent) > max(8192, 64 * count):
                return tree._candidate_evidence(x, None, require_same_normal=False)
            node = np.concatenate((tree._left[parent], tree._right[parent]))
            query = np.tile(query[~leaf], 2)
        rows, facets = (np.concatenate(items) for items in zip(*leaves))
        closest, bary = _closest(x[rows], tree._triangle_points[facets])
        d2 = _dot(x[rows] - closest, x[rows] - closest)
        best = np.full(count, np.inf)
        np.minimum.at(best, rows, d2)
        if not np.all(np.isfinite(best)):
            return tree._candidate_evidence(x, None, require_same_normal=False)
        tied = np.flatnonzero(d2 <= np.nextafter(best[rows] + tol**2, np.inf))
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
            best,
            np.ones(count, bool),
            ambiguous,
            ids[selected],
            bary[selected],
            tuple(visited),
            tuple(np.bincount(rows, minlength=count)),
        )
