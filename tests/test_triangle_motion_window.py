# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact triangle window reduction, including the topology-aware fallback."""

import numpy as np
import pytest

from agentfem import boundary_models as bm
from agentfem.boundary_models import _batch_triangle as batch
from agentfem.boundary_models.search import triangle_surface_bvh


def _native():
    kernel = batch._paired_kernel()
    if kernel:
        from agentfem import _hex_native
        if hasattr(_hex_native, "_triangle_window"):
            return _hex_native._triangle_window, kernel[1]
    pytest.skip("Compatible native triangle window unavailable.")


def test_window_preserves_external_id_order_and_reprojects_every_point(monkeypatch):
    _native()
    surface = bm.triangulated_rigid_surface(
        vertices=[(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., 1., 0.)],
        triangles=[(0, 1, 2), (1, 3, 2)], facet_ids=[2**60 + 7, 2**60 + 1])
    search = batch.FeatureSearch(triangle_surface_bvh(surface), motion_window=True)
    x = np.array([[.5, .5, .25], [.25, .25, .2], [.75, .75, .3], [-.25, 0., .1]])
    search.query(x)
    for dx in (0., -.02, .03):
        shifted = x + [dx, 0., .01]
        with monkeypatch.context() as m:
            m.setattr(batch, "_paired_kernel", lambda: None)
            portable = search.query(shifted)
        with monkeypatch.context() as m:
            m.setattr(search, "_project", lambda *args: pytest.fail("Expected native reduction"))
            native = search.query(shifted)
        for key, value in vars(portable).items():
            np.testing.assert_array_equal(getattr(native, key), value)
        # On the seam it is the smaller external ID, not the first slot.
        assert native.entity_ids[0] == 2**60 + (7 if dx < 0 else 1)
        np.testing.assert_array_equal(surface.facet_ids[native.facet_slots], native.entity_ids)


@pytest.mark.parametrize("leave_rim", [False, True])
def test_window_defers_distinct_nearest_points_to_rim_policy(leave_rim):
    surface = bm.triangulated_rigid_surface(
        vertices=[(-1., 0., 0.), (-1., 1., 0.), (-2., 0., 0.),
                  (1., 0., 0.), (2., 0., 0.), (1., 1., 0.)],
        triangles=[(0, 1, 2), (3, 4, 5)], facet_ids=[12, 4])
    search = batch.FeatureSearch(triangle_surface_bvh(surface), motion_window=True)
    x = np.array([[0., .25, 10.]])
    search.query(x + [.01, 0., 0.], leave_rim=leave_rim)
    tied = search.query(x, leave_rim=leave_rim)
    assert search.diagnostics()["cached_queries"] == 1
    assert bool(tied.ambiguous[0]) == (not leave_rim)
    np.testing.assert_array_equal(tied.closest_points[0], [1., .25, 0.])
    assert tied.entity_ids[0] == 4


def test_native_window_rejects_invalid_indices_and_incomplete_rows():
    project, order = _native()
    x = np.zeros((2, 3))
    tri = np.eye(3)[None]
    ids, facets = np.array([4], dtype=np.int64), np.zeros(2, dtype=np.int64)
    offsets = np.arange(3, dtype=np.int64)
    for bad in ([1, 1, 2], [0, 0, 2], [0, 2, 1], [0, 1, 3], [0, 1]):
        with pytest.raises(ValueError):
            project(x, tri, np.array(bad, dtype=np.int64), facets, ids, order, 0., 0.)
    for invalid in (-1, 1):
        with pytest.raises(IndexError):
            project(x, tri, offsets, facets+invalid, ids, order, 0., 0.)
    with pytest.raises(ValueError):
        project(x, tri, offsets, facets.astype(np.float64), ids, order, 0., 0.)
    with pytest.raises(ValueError):
        project(x, tri, offsets, facets, ids[:0], order, 0., 0.)
