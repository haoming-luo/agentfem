# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed generic Q1 algorithms retain shape, ties and path rejection."""
import numpy as np
import pytest
from agentfem import boundary_models
from agentfem._closed_q1_surface import ClosedQ1Surface
from agentfem._q1_swept_separation import separated_q1_paths
from test_closed_q1_surface import solid


def test_native_path_envelopes_match_reference_at_roundoff_boundaries():
    pytest.importorskip("agentfem._q1_native")
    from agentfem._contact_path_guard import _PathMotion, _norm3

    rng = np.random.default_rng(617)
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        bounds = runtime.execution.distance_bounds
        if not hasattr(bounds, "_relative_motion"):
            pytest.skip("Installed binary predates native path envelopes")
        for size in (1024, 4039):
            drift = np.array([47., -15., 99.])
            primary = drift + rng.normal(size=(121, 3)) * 1.e-5
            moves = drift + rng.normal(size=(size, 3)) * 1.e-4
            ref = _PathMotion(moves, primary)
            new = _PathMotion(moves, primary, _kernel=bounds._relative_motion)
            for attr in ("travel", "scale"):
                np.testing.assert_array_equal(getattr(new, attr), getattr(ref, attr))
            gaps = np.nextafter(ref.travel, np.inf)
            gaps[::4] = -0.001
            gaps[1::4] += 0.1
            path = ref.lower_bounds(gaps)
            np.testing.assert_array_equal(new.lower_bounds(gaps), path)
            position = rng.uniform(-2., 2., (size, 3))
            lo, hi = np.full(3, -1.), np.ones(3)
            position[:3] = [lo, hi, np.nextafter(hi, np.inf)]
            pad = 512 * np.finfo(float).eps
            distance = _norm3(np.maximum(np.maximum(lo-position, position-hi), 0.))
            expected = np.maximum(np.maximum(0., distance-pad), path)
            actual = bounds._outside_box(position, lo, hi, pad, path)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(new.unresolved(gaps, actual),
                                          ref.unresolved(gaps, expected))
            # No partial or strided pointer may reach a packed native kernel.
            assert bounds._outside_box(position, lo, hi, pad, None) is None
            assert bounds._outside_box(position, lo, hi, pad, path[1:]) is None
            assert bounds._relative_motion(moves[:, ::-1], primary, drift) is None
            with np.errstate(over="raise"):
                assert bounds._relative_motion(moves, primary, drift) is None
                assert bounds._outside_box(position, lo, hi, pad, path) is None
            with pytest.raises(ValueError, match="finite"):
                _PathMotion(moves * np.nan, primary, _kernel=bounds._relative_motion)


@pytest.mark.parametrize('concave', [False, True])
@pytest.mark.parametrize('shift', [0., 10000.])
def test_native_projection_classification_bounds_and_refit(concave, shift):
    pytest.importorskip('agentfem._q1_native')
    x, cells = solid(concave)
    # Warped Q1 faces, not a triangle approximation; retain closed orientation.
    x[:, 2] += .08*x[:, 0]*x[:, 1]
    x += shift
    points = np.array([[.21,.33,.12],[-.13,.31,.41],[-.12,-.22,.42],[-.13,-.23,-.34]]) + shift
    plain = ClosedQ1Surface(x, cells)
    with boundary_models.q1_contact_runtime(backend='native') as runtime:
        assert runtime.execution.summary()['project_batch']
        fast = ClosedQ1Surface(x, cells, execution=runtime.execution).refitted(x)
        a, b = fast.project(points, maximum_distance=.6), plain.project(points, maximum_distance=.6)
        for name in ('points','signed_gaps','weights','normals'):
            np.testing.assert_allclose(a[name], b[name], atol=2e-10, rtol=2e-10)
        for targets in (None, np.full(len(points), .2)):
            lower = fast.search.distance_lower_bounds(points, refinement_distance=targets)
            reference = plain.search.distance_lower_bounds(points, refinement_distance=targets)
            np.testing.assert_allclose(lower, reference, atol=2e-10, rtol=2e-10)
            assert np.all(lower <= np.abs(b['signed_gaps']) + 2e-10)
        assert runtime.statistics['winding_native'] > 0


def test_native_boxes_match_all_reference_nodes_across_refits():
    pytest.importorskip("agentfem._q1_native")
    from agentfem.boundary_models.rigid import TriangulatedRigidSurface
    from agentfem.boundary_models.search import TriangleSurfaceBVH
    from test_rigid_surface_search import _grid_surface

    surface = _grid_surface(15)
    before = TriangleSurfaceBVH(surface)
    original = before._lower.copy()
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        refit = getattr(runtime.execution.distance_bounds, "_refit_boxes", None)
        if refit is None:
            pytest.skip("Installed binary predates box refit")

        def checked(*args):
            assert refit(*args)
            return True

        current = before
        for scale in (0.3, -0.8, 0.):
            moved = surface.vertices.copy()
            moved[:, 2] += scale * np.sin(moved[:, 0] + moved[:, 1])
            candidate = TriangulatedRigidSurface(moved, surface.triangles, facet_ids=surface.facet_ids)
            plain = before._refitted(candidate)
            current = current._refitted(candidate, _refit_boxes=checked)
            for key in ("_lower", "_upper"):
                assert getattr(current, key).tobytes() == getattr(plain, key).tobytes()
                assert not getattr(current, key).flags.writeable
        np.testing.assert_array_equal(before._lower, original)


def test_native_face_enclosures_recompute_slabs_and_defer_uncertain_geometry():
    pytest.importorskip("agentfem._q1_native")
    from agentfem._q1_surface_search import Q1SurfaceSearch
    from test_q1_surface_search import square

    rng = np.random.default_rng(793)
    faces = square() + rng.uniform(-.07, .07, (128, 4, 3))
    faces += np.arange(len(faces))[:, None, None] * [2., 0., 0.]
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        prepare = getattr(runtime.execution.distance_bounds, "_prepare_enclosures", None)
        if prepare is None:
            pytest.skip("Installed Q1 binary predates fused enclosures")
        assert prepare(faces) is not None
        fast = Q1SurfaceSearch(faces, execution=runtime.execution)
        plain = Q1SurfaceSearch(faces)
        for attr in ("padding", "facet_scales", "_bound_lower", "_bound_upper",
                     "_bound_normals", "_slab_lower", "_slab_upper"):
            np.testing.assert_allclose(getattr(fast, attr), getattr(plain, attr),
                                       rtol=2.e-14, atol=2.e-14)
        # A late bad face must not leave a partially usable batch.
        faces[-1, 2] = faces[-1, 0]
        assert prepare(faces) is None
        with pytest.raises(ValueError, match="convex|Degenerate"):
            Q1SurfaceSearch(faces, execution=runtime.execution)


@pytest.mark.parametrize('workers', [1, 4])
def test_projection_rows_keep_mixed_candidate_counts_and_order(workers):
    pytest.importorskip('agentfem._q1_native')
    x, cells = solid()
    x[:, 2] += .08*x[:, 0]*x[:, 1]
    queries = np.array([[.21,.33,.12],[-.13,.31,.41],[-.12,-.22,.42],[-.13,-.23,-.34]])
    reference = ClosedQ1Surface(x, cells).project(queries, maximum_distance=.6)
    rows = np.arange(2053) % len(queries)
    with boundary_models.q1_contact_runtime(
        backend='native', projection_workers=workers
    ) as runtime:
        surface = ClosedQ1Surface(x, cells, execution=runtime.execution)
        actual = surface.project(queries[rows], maximum_distance=.6)
        assert runtime.statistics['strictly_ordered_points'] > 0
        for name in ('points', 'signed_gaps', 'weights', 'normals', 'facet_indices'):
            np.testing.assert_allclose(actual[name], reference[name][rows], atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("legacy", [False, True])
def test_batched_projection_repack_preserves_identity_and_limits(monkeypatch, legacy):
    pytest.importorskip("agentfem._q1_native")
    from types import SimpleNamespace
    from agentfem.boundary_models import _native_batch
    from agentfem._q1_surface_search import Q1SurfaceSearch, SurfaceOutsideSearchRadius
    from test_q1_surface_search import square

    if legacy:
        lib = _native_batch.load_library()
        old = SimpleNamespace(batch_boxes=lib.batch_boxes, project_rows=lib.project_rows)
        monkeypatch.setattr(_native_batch, "load_library", lambda: old)

    # Only one lane sees six sheets. A certified winner still reports the
    # full candidate count, and the other lanes keep their original IDs.
    patches = np.array([square() + [0, 0, z] for z in range(6)] + [square() + [12, 0, 0]])
    queries = np.array([[.21, .34, 2.2], [12.6, .23, .25]])
    expected = Q1SurfaceSearch(patches).project(queries, maximum_distance=4.)
    rows = (np.arange(517) % 4 != 0).astype(int)
    with boundary_models.q1_contact_runtime(backend="native", projection_workers=4) as runtime:
        surface = Q1SurfaceSearch(patches, execution=runtime.execution)
        actual = surface.project(queries[rows], maximum_distance=4.)
        for name in ("candidate_counts", "facet_indices", "points", "distances", "weights", "normals"):
            np.testing.assert_allclose(actual[name], expected[name][rows], atol=1e-12, rtol=1e-12)
        with pytest.raises(ValueError, match="query 0: candidate budget"):
            surface.project(queries[rows], maximum_distance=4., maximum_candidates=5)
        points = queries[rows]
        points[511] = [30., 0., 0.]
        with pytest.raises(SurfaceOutsideSearchRadius) as exc:
            surface.project(points, maximum_distance=4.)
        assert exc.value.query_index == 511

        # A single tie and an overflowing lane must both retain the original
        # query index, the tied facets, and the ability to retry after failure.
        from agentfem._q1_surface_search import AmbiguousSurfaceProjection
        for ties in (slice(16, 17), slice(16, None, 4)):
            points = queries[rows]
            points[ties, 2] = 2.5
            with pytest.raises(AmbiguousSurfaceProjection) as tie:
                surface.project(points, maximum_distance=4.)
            assert tie.value.query_index == 16
            assert set(tie.value.facets) == {2, 3}
        retry = surface.project(queries[rows], maximum_distance=4.)
        for name in ("candidate_counts", "facet_indices", "points", "distances", "weights", "normals"):
            np.testing.assert_array_equal(actual[name], retry[name])


def test_native_ties_and_invalid_queries_keep_reference_rejection():
    pytest.importorskip('agentfem._q1_native')
    x, cells = solid()
    with boundary_models.q1_contact_runtime(backend='native') as runtime:
        fast = ClosedQ1Surface(x, cells, execution=runtime.execution)
        plain = ClosedQ1Surface(x, cells)
        for surface in (fast, plain):
            with pytest.raises(ValueError):
                surface.project([[.5,.5,.5]], maximum_distance=1.)
            with pytest.raises(ValueError):
                surface.project([[np.nan,0.,0.]], maximum_distance=1.)


def test_projection_pruning_preserves_ambiguous_rows_and_candidate_budget():
    pytest.importorskip('agentfem._q1_native')
    from agentfem._q1_surface_search import AmbiguousSurfaceProjection, Q1SurfaceSearch
    from test_q1_surface_search import square

    # The nearest box is not first. Two close sheets tie for the last
    # query; its distant candidate must be restored on reference fallback.
    x = np.array([square()+[0, 0, z] for z in (.75, 0., .25)])
    points = np.array([[.31, .57, .01], [.23, .19, .24], [.4, .6, .125]])
    with boundary_models.q1_contact_runtime(backend='native') as runtime:
        fast = Q1SurfaceSearch(x, execution=runtime.execution)
        with pytest.raises(AmbiguousSurfaceProjection) as error:
            fast.project(points, maximum_distance=1.)
        assert error.value.query_index == 2
        with pytest.raises(ValueError, match='candidate budget'):
            fast.project(points[:1], maximum_distance=1., maximum_candidates=2)
        result = fast.project(points[:2], maximum_distance=1.)
        np.testing.assert_array_equal(result['candidate_counts'], [3, 3])
        np.testing.assert_array_equal(result['facet_indices'], [1, 2])


@pytest.mark.parametrize("shift", [0., 1.e5])
def test_skew_support_keeps_true_winner_and_restores_missing_projection(shift):
    pytest.importorskip("agentfem._q1_native")
    from agentfem._q1_surface_search import Q1SurfaceSearch, SurfaceOutsideSearchRadius
    from test_q1_surface_search import square

    # Within the warped AABB but separated from its convex hull by an
    # oblique support plane. The other surface has a true interior hit.
    skew = np.array([[0., 0., 0.], [1., 0., 0.], [.30, 1., .03], [0., .2, 0.]])
    x = np.array([skew, square() + [0., 0., .018]]) + shift
    q = np.array([[.88, .70, .015]]) + shift
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        surface = Q1SurfaceSearch(x, execution=runtime.execution)
        result = surface.project(q, maximum_distance=.01)
        assert result["candidate_counts"][0] == 2
        assert result["facet_indices"][0] == 1
        assert runtime.statistics["strictly_ordered_points"] == 1
        for key, value in Q1SurfaceSearch(x).project(q, maximum_distance=.01).items():
            np.testing.assert_allclose(result[key], value, atol=1e-10, rtol=1e-12)
        # If every candidate is excluded, missing projections must still
        # report the original row, not a fabricated zero-contact solution.
        with pytest.raises(SurfaceOutsideSearchRadius):
            surface.project(q, maximum_distance=.001)


def test_native_swept_does_not_certify_crossing():
    pytest.importorskip('agentfem._q1_native')
    x, cells = solid()
    start = np.array([[-.2,.3,.4], [-.2,-.3,.4], [2.,2.,2.]])
    end = np.array([[1.2,.3,.4], [-.1,-.3,.4], [3.,2.,2.]])
    with boundary_models.q1_contact_runtime(backend='native') as runtime:
        actual = runtime.execution.separated(x, x, cells, start, end, separated_q1_paths)
    np.testing.assert_array_equal(actual, separated_q1_paths(x,x,cells,start,end))
    assert not actual[0]
    assert actual[1:].all()


@pytest.mark.parametrize("offset", [0., 2.**20])
def test_swept_oblique_plane_keeps_transit_touch_and_co_motion(offset):
    """The swept boxes overlap even for points clear of the tilted face."""
    pytest.importorskip("agentfem._q1_native")
    cells = np.arange(4).reshape(1, 4)
    old = np.array([[0.,0.,0.], [1.,0.,.5], [1.,1.,.75], [0.,1.,.25]]) + offset
    shift = np.array([.25, -.25, .5])
    new = old + shift
    center = old.mean(axis=0)
    eps = np.spacing(center[2])
    start = center + np.array([[0., 0., z] for z in (.125, -.125, .125, 0., eps, eps)])
    end = start + shift
    end[2, 2] -= .25
    end[5] = center + shift
    reference = separated_q1_paths(old, new, cells, start, end)
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        result = runtime.execution.separated(old, new, cells, start, end, separated_q1_paths)
    np.testing.assert_array_equal(result, reference)
    assert result[:4].tolist() == [True, True, False, False]
    assert not result[-1]


@pytest.mark.parametrize("offset", [0., 2.**20])
def test_regional_sweep_bounds_moving_cube_and_never_certifies_transit(offset):
    pytest.importorskip("agentfem._q1_native")
    from agentfem.boundary_models._native_swept import make_swept
    kernel = make_swept()._exterior_clearance
    x, cells = solid()
    # The upper face moves. The lower face stays fixed: its near neighbours
    # should not all be reprojected just because the opposite side moves.
    x += offset
    y = x.copy()
    y[4:, 2] += .5
    a = np.array([[.25,.5,-.125]]*5) + offset
    b = a.copy()
    b[:, 2] += [0., .0625, .125, .25, 2.]
    gaps = np.full(len(a), .125)
    bound = kernel(x, y, cells, a, b, gaps)
    assert np.all(bound[:2] > 0)
    assert np.all(bound[:2] <= [.125, .0625])
    np.testing.assert_array_equal(bound[2:], 0.)
    assert kernel(x, y, cells, a, b, -gaps) is None
    assert kernel(x, y, cells, a, b, gaps[:-1]) is None
    assert kernel(x, y, cells, a, b, gaps * np.nan) is None
    assert kernel(x, y, cells + len(x), a, b, gaps) is None
    np.testing.assert_array_equal(
        kernel(x * 1.e-170, y * 1.e-170, cells, a * 1.e-170, b * 1.e-170, gaps * 1.e-170),
        0.)
    # Refit with different positions and the same connectivity.
    np.testing.assert_array_equal(kernel(x, x-[0.,0.,.25], cells, a, a, gaps), 0.)


def test_regional_sweep_keeps_first_contact_retry_and_crossing_detection():
    pytest.importorskip("agentfem._q1_native")
    from agentfem._contact_path_guard import ContactPathResolutionError
    from agentfem._deformable_q1_contact import DeformableQ1Penalty
    from agentfem._interface_quadrilateral import BilinearReferenceTrace
    from agentfem.mechanics._deformable_contact_explicit import DeformableQ1ContactResidual

    x, cells = solid()
    primary = BilinearReferenceTrace(x, cells, tolerance=1.e-10)
    grid = np.linspace(.1, .9, 24)
    points = np.array([[u, v, -.01] for v in grid for u in grid])
    rows = np.arange(len(points)).reshape(24, 24)[:-1, :-1].ravel()
    faces = rows[:, None] + [0, 1, 25, 24]
    secondary = BilinearReferenceTrace(points, faces, tolerance=1.e-10)
    mask = np.arange(len(points)) % 17 != 0
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        op = DeformableQ1Penalty(
            secondary, primary, candidate_nodes=mask, penalty=100., search_radius=.2,
            geometry_policy="reviewed_closed_solid", execution=runtime.execution)
        r = object.__new__(DeformableQ1ContactResidual)
        r.operator = op
        r._separation_anchor = None
        s, p = np.zeros_like(points), np.zeros_like(x)
        r.accepted = (s.copy(), p.copy(), op.evaluate(s, p))
        p[4:, 2] = .25
        assert r._evaluate_contact((s, p)).projection is None
        s[::3, 2] = .025
        fast = r._evaluate_contact((s, p))
        exact = op.evaluate(s, p)
        np.testing.assert_array_equal(fast.projection_indices, np.flatnonzero(s[mask, 2]))
        np.testing.assert_array_equal(fast.secondary_residual, exact.secondary_residual)
        np.testing.assert_array_equal(fast.primary_residual, exact.primary_residual)
        assert fast.potential_energy == exact.potential_energy > 0.
        s[:, 2] = 1.35
        with pytest.raises(ContactPathResolutionError):
            r._evaluate_contact((s, p))
        s.fill(0.)
        assert r._evaluate_contact((s, p)).projection is None


def test_regional_sweep_cannot_exclude_an_intersection_with_a_warped_patch():
    pytest.importorskip("agentfem._q1_native")
    from agentfem.boundary_models._native_swept import make_swept
    separate = make_swept()
    kernel = separate._exterior_clearance
    rng = np.random.default_rng(174)
    a = np.array([[0.,0.,0.], [1.,0.,.1], [1.,1.,-.1], [0.,1.,.1]])
    b = a + rng.uniform(-.15, .15, a.shape)
    u, v, t = rng.uniform(.01, .99, (3, 256))
    w = np.column_stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v))
    hit = w @ a + t[:, None] * (w @ (b-a))
    start = hit.copy()
    start[:, 2] -= 1.
    end = start + (hit-start) / t[:, None]
    bound = kernel(a, b, np.arange(4)[None], start, end, np.full(len(t), .5))
    np.testing.assert_array_equal(bound, 0.)
    # Change query order and count after the first pass. The current paths
    # all hit the moving patch, so no row can be certified as separated.
    cells = np.arange(4)[None]
    for query in (slice(None, None, -27), slice(None, None, 31)):
        actual = separate(a, b, cells, start[query], end[query], separated_q1_paths)
        np.testing.assert_array_equal(actual, False)


@pytest.mark.parametrize("legacy", [False, True])
def test_swept_reuses_topology_not_positions(monkeypatch, legacy):
    from types import SimpleNamespace
    from agentfem.boundary_models import _native_swept as swept

    pytest.importorskip("agentfem._q1_native")
    lib = swept.load_library()
    if legacy:
        packed = SimpleNamespace(swept_candidates=lib.swept_candidates)
        monkeypatch.setattr(swept, "load_library", lambda: packed)
    else:
        assert hasattr(lib, "swept_indexed_candidates")
    separated = swept.make_swept()
    x, cells = solid()
    # Non-contiguous coordinates, a sparse numbering, then a topology
    # edit with unchanged shape. Refit must never read stale positions.
    coords = np.vstack([x, x + 8]).T.copy().T
    cells = cells.astype(np.int32)
    start = np.array([[-.2, .3, .4], [7.8, 8.3, 8.4], [20., 20., 20.]])
    end = start + [1.4, 0., 0.]
    for shift in (0., 3., 0.):
        if shift:
            cells += len(x)
        old = coords + [0., shift, 0.]
        expected = separated_q1_paths(old, coords, cells, start, end)
        actual = separated(old, coords, cells, start, end, separated_q1_paths)
        np.testing.assert_array_equal(actual, expected)
    assert actual.tolist() == [True, False, True]


def test_reference_and_missing_native_fallback(monkeypatch):
    from agentfem.boundary_models import _native_library
    def missing(*args):
        raise ImportError('not installed')
    monkeypatch.setattr(_native_library.importlib, 'import_module', missing)
    with boundary_models.q1_contact_runtime() as runtime:
        assert runtime.execution.summary()['identity']['arithmetic'] == 'reference'
    with pytest.raises(RuntimeError, match='unavailable'):
        boundary_models.q1_contact_runtime(backend='native')
    with pytest.raises(ValueError):
        boundary_models.q1_contact_runtime(projection_workers=True)


def test_stale_batch_extension_falls_back_before_worker_setup(monkeypatch):
    from types import SimpleNamespace
    from agentfem.boundary_models import _native_library
    monkeypatch.setattr(_native_library.importlib, 'import_module',
                        lambda name: SimpleNamespace(__file__='old-extension'))
    monkeypatch.setattr(_native_library.ctypes, 'CDLL', lambda path: object())
    with boundary_models.q1_contact_runtime() as runtime:
        assert runtime.execution.summary()['identity']['arithmetic'] == 'reference'
    with pytest.raises(RuntimeError, match='unavailable') as caught:
        boundary_models.q1_contact_runtime(backend='native')
    assert 'Rebuild' in str(caught.value.__cause__)


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e6])
def test_warped_patch_curvature_never_discards_the_query(scale):
    pytest.importorskip("agentfem._q1_native")
    from agentfem._q1_surface_geometry import q1_closest_point

    x = scale * np.array([[0., 0, 0], [1., 0, 0], [1., 1., .5], [0, 1., 0]])
    with boundary_models.q1_contact_runtime(backend="native") as runtime:
        for point in ([.35, .5, .07], [.5, .5, 4.]):
            p = scale * np.array(point)
            expected = q1_closest_point(x, p)
            result = runtime.closest(x, p, q1_closest_point)
            for actual, target in zip(result, expected, strict=True):
                np.testing.assert_allclose(actual, target, rtol=2.e-13, atol=2.e-14)
        # det H at (0,0) is 1 - (.5 * 4)^2 < 0 for the second query.
        assert runtime.statistics["closest_fallback"] == 1
        assert runtime.statistics["closest_native"] == 1


def test_native_direct_projection_validates_buffer_and_lifetime():
    module = pytest.importorskip('agentfem._q1_native')
    assert module.projection_policy == 'scale-conditioned-margin+bernstein-gmp-v1'
    runtime = boundary_models.q1_contact_runtime(backend='native')
    for vertices in (np.zeros((3,3)), np.full((4,3),np.nan), np.ones((4,3),dtype=complex)):
        with pytest.raises(ValueError):
            runtime.closest(vertices,np.zeros(3),None)
    runtime.close()
    runtime.close()
    with pytest.raises(RuntimeError,match='closed'):
        runtime.closest(np.zeros((4,3)),np.zeros(3),None)
    with pytest.raises(RuntimeError,match='closed'):
        runtime.__enter__()


@pytest.mark.parametrize('workers', [1, 2, 4])
def test_winding_disjoint_slices_preserve_query_order_and_fallback(workers):
    pytest.importorskip('agentfem._q1_native')
    x, cells = solid(True)
    points = np.tile([[.21, .33, .12], [1.2, 1.3, .41]], (65, 1))
    surface = ClosedQ1Surface(x, cells)
    expected = surface._inside_batch_reference(points)
    with boundary_models.q1_contact_runtime(
        backend='native', projection_workers=workers
    ) as runtime:
        np.testing.assert_array_equal(
            runtime.inside(surface, points, surface._inside_batch_reference), expected)
        native = runtime.winding

        def failed_slice(n, *args):
            # A nonzero native status invalidates its whole slice, even if it
            # wrote some outputs. Other slices may still resolve normally.
            status = native(n, *args)
            if args[-5][0, 0] < 1:
                args[-1].fill(7)
                return -1
            return status

        runtime.winding = failed_slice
        np.testing.assert_array_equal(
            runtime.inside(surface, points, surface._inside_batch_reference), expected)
        assert runtime.statistics['winding_fallback'] > 0


@pytest.mark.parametrize("size", [1, 255, 256, 4097])
def test_vertex_bounds_match_strided_and_dense_reductions(size):
    from agentfem.boundary_models.rigid import _vertex_bounds

    vertices = np.random.default_rng(size).normal(size=(size, 3))
    for x in (vertices, vertices[::-1], np.asfortranarray(vertices)):
        lo, hi = _vertex_bounds(x)
        np.testing.assert_array_equal(lo, x.min(axis=0))
        np.testing.assert_array_equal(hi, x.max(axis=0))


def test_swept_handoff_reuses_boxes_only_for_identical_motion(monkeypatch):
    from types import SimpleNamespace
    from agentfem.boundary_models import _native_swept as swept

    pytest.importorskip("agentfem._q1_native")
    lib = swept.load_library()
    if not hasattr(lib, "swept_prepared_candidates"):
        pytest.skip("older native ABI")
    calls = []

    def prepared(*args):
        calls.append(len(args))
        return lib.swept_prepared_candidates(*args)

    # Bind real ctypes signatures through the same factory first.
    monkeypatch.setattr(swept, "load_library", lambda: lib)
    swept.make_swept()
    monkeypatch.setattr(swept, "load_library", lambda: SimpleNamespace(
        swept_prepared_candidates=prepared, swept_candidates=lib.swept_candidates,
        swept_indexed_candidates=lib.swept_indexed_candidates,
        swept_exterior_clearance=lib.swept_exterior_clearance))
    separate = swept.make_swept()
    x, cells = solid()
    old, new = np.vstack([x, x+8.]), np.vstack([x, x+8.])
    a = np.array([[-.2, .3, .4], [7.8, 8.3, 8.4], [20., 20., 20.]])
    b = a + [1.4, 0., 0.]
    for change in ("none", "old", "new", "topology"):
        assert separate._exterior_clearance(old, new, cells, a[:1], b[:1], np.array([.1])) is not None
        if change == "old":
            old[:] += 3.
        if change == "new":
            new[:] += 3.
        if change == "topology":
            cells = cells + len(x)
        result = separate(old.copy(), new.copy(), cells, a, b, separated_q1_paths)
        np.testing.assert_array_equal(result, separated_q1_paths(old, new, cells, a, b))
    assert len(calls) == 1
