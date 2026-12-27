# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One-time, bounded spatial search for moving triangle and Q1 patches."""

import numpy as np

from ._resident_projection import project
from ._triangle_arrays import dot


def _chunks(counts, budget=131072):
    """Bound storage before materializing variable-length KD tree results."""
    stops = np.cumsum(counts)
    if counts.max() > budget:
        raise ValueError("Contact neighborhood too dense for bounded search.")
    start = 0
    while start < len(counts):
        previous = stops[start-1] if start else 0
        end = int(np.searchsorted(stops, previous + budget, side="right"))
        yield slice(start, end)
        start = end


def candidates(points, patches, motion):
    """Never prune a face that can be closest within the displacement budget.

    A fixed material point on either patch type is a convex combination of
    nodes. Its distance to the query changes by at most 2*motion, as does
    any rival's. Thus an initial upper witness plus 4*motion covers every
    possible competitor, including intermittent crossings. Keep ambiguous
    reference projections for the ordinary trial certificate.
    """
    from scipy.spatial import cKDTree

    centers = patches.mean(axis=1)
    radii = np.linalg.norm(patches - centers[:, None], axis=2).max(axis=1)
    tree = cKDTree(centers)
    distance, witness = tree.query(points)
    # The centroid is on both a simplex and a cyclic bilinear patch. A
    # resolved projection on that patch often gives a much smaller ball.
    _, _, proposed, _, _, pad, valid = project(np, points, patches[witness])
    scale = max(np.abs(patches).max(), np.abs(points).max(), radii.max(), motion)
    roundoff = 256 * np.finfo(float).eps * scale
    upper = np.where(valid, np.minimum(distance, proposed + 8*pad), distance) + roundoff
    limit = upper + 4 * motion
    lo, hi = patches.min(axis=1), patches.max(axis=1)
    # One remote oversized face must not expand every small-face query.
    # Bin by radius exponent, then spatially partition centers in each bin.
    exponents = np.frexp(radii)[1]
    bins = np.unique(exponents)
    owners, indices = [], []
    broad = 0
    totals = np.zeros(len(points), dtype=np.int64)
    for exponent in bins:
        labels = np.flatnonzero(exponents == exponent)
        index = tree if len(bins) == 1 else cKDTree(centers[labels])
        radius = limit + radii[labels].max()
        counts = index.query_ball_point(points, radius, return_length=True)
        broad += int(counts.sum())
        for part in _chunks(counts):
            if not counts[part].any():
                continue
            lists = index.query_ball_point(points[part], radius[part], return_sorted=True)
            row = np.repeat(np.arange(part.start, part.stop), counts[part])
            ids = labels[np.concatenate(lists).astype(np.int64, copy=False)]
            delta = np.maximum(0., np.maximum(lo[ids] - points[row], points[row] - hi[ids]))
            keep = dot(delta, delta) <= limit[row]**2
            row, ids = row[keep], ids[keep]
            # AABB overlap alone can leave both triangles of every square.
            # Apply the certified lower bound only to non-witness candidates.
            other = np.flatnonzero(ids != witness[row])
            if len(other):
                _, _, dist, _, _, err, ok = project(np, points[row[other]], patches[ids[other]])
                keep = np.ones(len(ids), dtype=bool)
                keep[other] = ~ok | (dist <= limit[row[other]] + 8*err)
                row, ids = row[keep], ids[keep]
            np.add.at(totals, row, 1)
            if totals.max() > 64:
                raise ValueError("Need at most 64 conservative contact candidates per query.")
            owners.append(row)
            indices.append(ids)
    if not totals.min():
        raise ValueError("Contact search lost reference coverage.")
    owner, ids = np.concatenate(owners), np.concatenate(indices)
    order = np.lexsort((ids, owner))
    owner, ids = owner[order], ids[order]
    start = np.cumsum(totals) - totals
    slot = np.arange(len(ids)) - start[owner]
    selected = np.broadcast_to(ids[start, None], (len(points), totals.max())).copy()
    selected[owner, slot] = ids
    mask = np.arange(totals.max()) < totals[:, None]
    stats = dict(queries=len(points), faces=len(patches), all_pairs=len(points)*len(patches),
                 candidates=len(ids), padded_candidates=selected.size, max_candidates=int(totals.max()),
                 bins=len(bins), broad_candidates=broad)
    return selected, mask, upper + 2 * motion, stats
