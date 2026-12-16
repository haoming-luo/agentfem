# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Instance-local native batch search; preserves reference fallback and ties."""
import ctypes
from ._native_library import load_library
import numpy as np
from agentfem import _q1_surface_search as module
from ._cell_batches import CellBatches

def make_batch(statistics, variant='bernstein-convex', workers=1, rejected_evaluator=None):
    statistics.update(prepared_points=0, strictly_ordered_points=0, process_oracle_batches=0, process_oracle_points=0)
    if variant != 'bernstein-convex':
        raise ValueError('Only the certified Bernstein-convex filter is packaged')
    library = load_library()
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    integer = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    boxes = library.batch_boxes
    boxes.argtypes = [ctypes.c_int64] * 4 + [real, ctypes.c_double] + [real] * 2 + [integer] * 7
    boxes.restype = ctypes.c_int
    projection = library.project_rows
    projection.argtypes = ([ctypes.c_int64, real] + [integer] * 4 +
                           [ctypes.c_int64] * 2 + [real, real, ctypes.c_double, integer, real])
    projection.restype = None
    search = getattr(library, "compact_search_lane", None)
    if search is not None:
        search.argtypes = ([ctypes.c_int64] * 2 + boxes.argtypes + [ctypes.c_int64, integer, integer]
                           + projection.argtypes[7:])
        search.restype = ctypes.c_int
    projection = CellBatches(projection, workers=workers, shared=range(5, 12), minimum=512)

    def project(self, points, reference, **options):

        raw = np.asarray(points)
        radius = options.get('maximum_distance')
        if raw.ndim != 2 or raw.shape[1:] != (3,) or np.iscomplexobj(raw) or (not np.isfinite(raw).all()) or (not len(raw)) or (not isinstance(radius, (int, float))) or (not np.isfinite(radius)) or (radius <= 0):
            return reference(points, **options)
        points = np.ascontiguousarray(raw, dtype=float)
        tree = self.tree
        n = len(points)
        nn = len(tree._facet)
        maximum_candidates = options.get('maximum_candidates', 128)
        normal_policy = options.get('require_unique_normal', True)
        if (not isinstance(maximum_candidates, int) or isinstance(maximum_candidates, bool)
                or maximum_candidates <= 0 or not isinstance(normal_policy, bool)
                or (not normal_policy and self.node_ids is None)):
            return reference(points, **options)
        # Enforce the caller's budget in the search, before projecting a row.
        capacity = min(64, maximum_candidates)
        counts = np.empty(n, dtype=np.int64)
        bounds = (np.ascontiguousarray(tree._lower), np.ascontiguousarray(tree._upper))
        topology = tuple(np.ascontiguousarray(a, dtype=np.int64)
                         for a in (tree._left, tree._right, tree._facet))

        def locate(start, stop):
            # Shared tree, private traversal stack, disjoint candidate rows.
            return boxes(stop-start, nn, tree._root, capacity, points[start:stop],
                         radius + self.padding, *bounds, *topology,
                         np.empty(nn, dtype=np.int64), np.empty(nn, dtype=np.int64),
                         counts[start:stop], ids[start:stop])

        nf = len(self.vertices)
        if self.facet_scales.shape != (nf,) or self.vertices.shape != (nf, 4, 3):
            raise ValueError("Invalid Q1 projection geometry layout.")
        geometry = (nf, np.ascontiguousarray(self.vertices),
                    np.ascontiguousarray(self.facet_scales), radius)
        winner = np.empty(n, dtype=np.int64)
        compact = False
        if search is not None:
            # One winner per query and a bounded overflow area for ties.
            # A full lane retries with the original full-width search.
            starts = np.empty(n, dtype=np.int64)
            output = np.empty((n + max(64, n), 13))
            status = np.empty(len(output), dtype=np.int64)
            ids = np.empty_like(status)

            def project_lane(first, stride):
                return search(first, stride, n, nn, tree._root, capacity, points,
                              radius + self.padding, *bounds, *topology,
                              np.empty(nn, dtype=np.int64), np.empty(nn, dtype=np.int64),
                              counts, ids, (len(status)-n)//stride, starts, winner,
                              *geometry, status, output)

            outcomes = projection.map_lanes(n, project_lane)
            if min(outcomes) < 0:
                return reference(points, **options)
            compact = not any(outcomes)
        prefix = dict(getattr(self, '_retry_projection_prefix', {}))
        policy = (float(radius), maximum_candidates, normal_policy)
        if not compact:
            ids = np.empty((n, capacity), dtype=np.int64)
            if any(projection.map_slices(n, locate)):
                return reference(points, **options)
            ends = np.cumsum(counts)
            starts = ends - counts
            output = np.empty((ends[-1], 13))
            status = np.empty(ends[-1], dtype=np.int64)
            projection(n, points, ids, counts, starts, winner, capacity,
                       *geometry, status, output)
        eligible = winner >= 0
        fast_rows = np.flatnonzero(eligible)
        if compact:
            fast_winners = fast_rows
            fast_facets = winner if len(fast_rows) == n else winner[fast_rows]
        else:
            fast_winners = starts[fast_rows] + winner[fast_rows]
            fast_facets = ids[fast_rows, winner[fast_rows]]
        statistics['prepared_points'] += n
        statistics['strictly_ordered_points'] += len(fast_rows)
        slow = np.flatnonzero(~eligible)
        # Only the reference fallback needs expanded candidate arrays.
        local, slot = np.nonzero(np.arange(capacity) < counts[slow, None])
        rows = slow[local]
        positions = starts[rows] + slot
        vertices = self.vertices[ids[positions] if compact else ids[rows, slot]]
        queries = points[rows]
        status = status[positions]

        def saved(vertices, point):
            if self.execution is None:
                return module.q1_closest_point(vertices, point)
            return self.execution.closest(vertices, point, module.q1_closest_point)
        overlap = tree.overlapping_facets
        cache = {}
        for k in np.flatnonzero(status):
            o = output[positions[k]]
            cache[vertices[k].tobytes(), queries[k].tobytes()] = (o[:2], o[2:6], o[6:9], o[9:12], float(o[12]))
        fallback = module.q1_closest_point if rejected_evaluator is not None else saved
        failed = np.flatnonzero(status == 0)
        rejected = {(vertices[k].tobytes(), queries[k].tobytes()) for k in failed}
        if len(failed) >= 8:
            if rejected_evaluator is not None and len(failed) >= 64:
                recovered = rejected_evaluator(vertices[failed], queries[failed])
                statistics['process_oracle_batches'] += 1
                statistics['process_oracle_points'] += len(failed)
            else:
                from agentfem._q1_surface_geometry import _warped_recovery
                recovered = _warped_recovery(vertices[failed], queries[failed])
            if len(recovered) != len(failed):
                raise RuntimeError('Projection worker returned an incomplete batch.')
            for k, answer in zip(failed, recovered, strict=True):
                if answer is not None:
                    cache[vertices[k].tobytes(), queries[k].tobytes()] = answer
        box_radius = radius + self.padding
        box_cache = {}
        for i in slow:
            faces = ids[starts[i]:starts[i]+counts[i]] if compact else ids[i, :counts[i]]
            box_cache[(points[i]-box_radius).tobytes(), (points[i]+box_radius).tobytes()] = 2*faces

        def cached_closest(x, p):
            key = (np.asarray(x).tobytes(), np.asarray(p).tobytes())
            if key not in cache:
                cache[key] = (fallback if key in rejected else saved)(x, p)
            return cache[key]

        def cached_overlap(lower, upper):
            key = (np.asarray(lower).tobytes(), np.asarray(upper).tobytes())
            return box_cache[key] if key in box_cache else overlap(lower, upper)

        def exact_rows(query):
            return reference(query, _closest=cached_closest, _overlap=cached_overlap, **options)
        try:
            if not len(fast_rows):
                return exact_rows(points)
            # Gather each winning row once. Only the checked transport below
            # this provider owns detached, contiguous output fields.
            if len(slow):
                selected = np.empty((n, 11))
                selected[fast_rows] = output[fast_winners, 2:]
                facets = np.empty(n, dtype=np.int64)
                facets[fast_rows] = fast_facets
            else:
                selected = output[:n, 2:] if compact else output[fast_winners, 2:]
                facets = fast_facets
            result = dict(facet_indices=facets, weights=selected[:, :4],
                          points=selected[:, 4:7], normals=selected[:, 7:10],
                          distances=selected[:, 10], candidate_counts=counts,
                          unique_normal_required=normal_policy)
            if len(slow):
                try:
                    resolved = exact_rows(points[slow])
                except module.AmbiguousSurfaceProjection as error:
                    raise module.AmbiguousSurfaceProjection(int(slow[error.query_index]), facets=error.facets, distances=error.distances, point_separation=error.point_separation, distance_tolerance=error.distance_tolerance) from error
                except module.SurfaceOutsideSearchRadius as error:
                    raise module.SurfaceOutsideSearchRadius(int(slow[error.query_index])) from error
                except ValueError as error:
                    import re
                    match = re.match('Q1 query (\\d+):', str(error))
                    if match:
                        i = int(match.group(1))
                        raise ValueError(re.sub('^Q1 query \\d+:', f'Q1 query {slow[i]}:', str(error))) from error
                    raise
                for name in result:
                    if name != 'unique_normal_required':
                        result[name][slow] = resolved[name]
            self._retry_projection_prefix = {}
            return result
        except BaseException:
            if len(fast_rows):
                prefix.update(getattr(self, '_retry_projection_prefix', {}))
                for i, k, facet in zip(fast_rows, fast_winners, fast_facets):
                    o = output[k]
                    record = (o[:2], o[2:6], o[6:9], o[9:12], float(o[12]))
                    prefix[policy, points[i].tobytes()] = ((int(facet), record), int(counts[i]))
                self._retry_projection_prefix = prefix
            raise
    project.close = projection.close
    return project
