# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Conservative coverage, deterministic ordering and bounded search work."""

import json

import numpy as np
import pytest

from agentfem._q1_surface_geometry import q1_closest_point
from agentfem.boundary_models._resident_contact import _candidates, bind_contact
from agentfem.boundary_models._resident_search import candidates
from agentfem.boundary_models.rigid import _closest_point_on_triangle


def grid(n):
    y, x = np.indices((n+1, n+1), dtype=float)
    nodes = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    origin = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    cells = origin[:, None] + [0, 1, n+2, n+1]
    points = nodes[origin] + [.72, .28, .01]
    return nodes, cells, points


def test_size_partition_excludes_remote_giant_without_missing_local_faces():
    vertices, faces, query = grid(32)
    giant = np.array([[100., 0., 0.], [180., 0., 0.], [180., 80., 0.], [100., 80., 0.]])
    faces = np.vstack((faces, len(vertices) + np.arange(4)))
    points = np.vstack((vertices, giant, query))
    with pytest.raises(ValueError, match="too dense"):
        _candidates(query, points[faces], .02)
    options = dict(query=np.arange(len(points)-len(query), len(points)), faces=faces,
                   motion=.02, penalty=40.)
    plan = bind_contact(np, np.copy, points, [options])
    stats = json.loads(json.dumps(plan.search_stats))
    assert stats["bins"] == 2 and stats["all_pairs"] == len(faces)*len(query)
    assert stats["broad_candidates"] < 6*len(query)
    assert stats["max_candidates"] == 1 and stats["candidates"] == len(query)
    assert stats["padded_candidates"] == len(query)
    assert stats["all_pairs"] > 1000*stats["candidates"]
    np.testing.assert_array_equal(plan.incidence[len(query):], faces[:-1].ravel())
    end = points.copy()
    end[-len(query):, 2] -= .015
    sec, _, gaps, _, ok = plan.evaluate(end, points)
    assert ok
    np.testing.assert_allclose(gaps, -.005, atol=1.e-14)
    np.testing.assert_allclose(sec[:, 2], -.2, atol=1.e-14)
    # Excluded nodes still participate in the motion-budget guard.
    end[len(vertices)] += .1
    assert not plan.evaluate(end, points)[-1]


@pytest.mark.parametrize("n", [8, 32, 64])
def test_reference_projection_prunes_diagonal_rivals(n):
    nodes, faces, query = grid(n)
    triangles = faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    ids, mask, _, stats = candidates(query, nodes[triangles], .02)
    _, old_mask = _candidates(query, nodes[triangles], .02)
    assert old_mask.sum() == 2*n*n and mask.sum() == n*n
    assert stats["max_candidates"] == 1 and stats["all_pairs"] == 2*n**4
    np.testing.assert_array_equal(ids[:, 0], np.arange(0, len(triangles), 2))


@pytest.mark.parametrize("width", [3, 4])
def test_moving_winners_are_always_retained_against_exhaustive_geometry(width):
    rng = np.random.default_rng(83)
    patches = []
    # Distinct scale bins and several narrow neighbouring surfaces.
    for left, right in zip((0., .8, .92, 1.13, 1.31), (.8, .92, 1.13, 1.31, 3.), strict=True):
        patches.append([[left, 0., 0.], [right, 0., 0.], [right, 1., .04], [left, 1., 0.]])
    faces = np.array(patches)
    if width == 3:
        faces = faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    points = np.column_stack((rng.uniform(.7, 1.45, 14), rng.uniform(.2, .8, 14),
                              rng.uniform(-.02, .03, 14)))
    motion = .11
    ids, mask, upper, _ = candidates(points, faces, motion)
    winners = []
    for dx in (-.1, -.05, 0., .05, .1):
        moved = faces + rng.uniform(-.014, .014, faces.shape)
        shifted = points + [dx, 0., 0.]
        if width == 3:
            dist = [[np.linalg.norm(p - _closest_point_on_triangle(p, *face)) for face in moved]
                    for p in shifted]
        else:
            dist = [[q1_closest_point(face, p)[-1] for face in moved] for p in shifted]
        best = np.argmin(dist, axis=1)
        winners.append(best)
        assert ((ids == best[:, None]) & mask).any(axis=1).all()
        assert (np.min(dist, axis=1) <= upper).all()
    assert np.any(winners[0] != winners[-1])
    for row in range(len(points)):
        assert (np.diff(ids[row, mask[row]]) > 0.).all()


def test_reject_genuinely_dense_coverage_before_stepping():
    vertices, faces, query = grid(1)
    dense = np.repeat(vertices[faces], 65, axis=0)
    with pytest.raises(ValueError, match="64"):
        candidates(query, dense, .02)
