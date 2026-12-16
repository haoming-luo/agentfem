# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Affine acceleration checked against the independent polynomial route."""

import numpy as np
import pytest

from agentfem import _q1_surface_geometry as geometry


@pytest.mark.parametrize("scale", [1.e-6, 1., 1.e6])
def test_warped_batch_reuses_validation_not_positions(scale):
    rng = np.random.default_rng(8305)
    faces = np.tile(np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 0]]), (32, 1, 1))
    faces[1:, 2, 2] = rng.uniform(.01, .3, len(faces)-1)
    queries = rng.uniform(-.75, 1.75, (len(faces), 3))
    queries[1] = faces[1, 1]
    queries[2] = (faces[2, 0] + faces[2, 1]) * .5
    faces *= scale
    queries *= scale
    recovered = geometry._warped_recovery(faces, queries)
    assert recovered[0] is None  # planar: retain scalar path
    for i, answer in enumerate(recovered[1:], 1):
        expected = geometry.q1_closest_point(faces[i], queries[i])
        for actual, value in zip(answer, expected, strict=True):
            np.testing.assert_array_equal(actual, value)
    faces[3] = 0.
    assert geometry._warped_recovery(faces, queries) == [None] * len(faces)


def test_warped_projection_does_not_depend_on_basix_batch_rounding(monkeypatch):
    # Some BLAS builds change the last bits of Q1 values and derivatives
    # when unrelated points are tabulated in the same call.
    element = geometry._element()

    class BatchRounding:
        def tabulate(self, order, uv):
            table = element.tabulate(order, uv)
            if len(uv) > 1 and order == 1:
                table = table.copy()
                table[:, :, 2, 0] -= np.finfo(float).eps / 8
            return table

    face = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., .2], [0., 1., 0.]])
    points = np.array([[.5, 0., 0.], [1., 0., 0.], [.3, .4, .15], [1.2, .6, .1]])
    monkeypatch.setattr(geometry, "_element", BatchRounding)
    expected = [geometry.q1_closest_point(face, point) for point in points]
    actual = geometry._warped_recovery(np.tile(face, (len(points), 1, 1)), points)
    for row, reference in zip(actual, expected, strict=True):
        for value, target in zip(row, reference, strict=True):
            np.testing.assert_array_equal(value, target)


def test_one_unresolved_root_does_not_reuse_neighbors_or_hide_other_projections(monkeypatch):
    face = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., .2], [0., 1., 0.]])
    points = np.array([[.3, .4, .15], [.8, .1, .05], [1.2, .6, .1]])
    expected = [geometry.q1_closest_point(face, point) for point in points]
    original = geometry._projection_roots
    calls = iter(range(3))

    def roots(equation):
        if next(calls) == 1:
            raise np.linalg.LinAlgError("unresolved")
        return original(equation)

    monkeypatch.setattr(geometry, "_projection_roots", roots)
    result = geometry._warped_recovery(np.tile(face, (3, 1, 1)), points)
    assert result[1] is None
    for i in (0, 2):
        for value, reference in zip(result[i], expected[i], strict=True):
            np.testing.assert_array_equal(value, reference)


def test_random_affine_queries_match_polynomial_oracle():
    rng = np.random.default_rng(314)
    for _ in range(80):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        a, b = rotation[:, 0], 0.7 * rotation[:, 0] + 0.4 * rotation[:, 1]
        vertices = np.array([np.zeros(3), a, a + b, b])
        point = rng.uniform(-0.8, 1.8, size=3)
        fast = geometry.q1_closest_point(vertices, point)
        reference = geometry._q1_closest_point_polynomial(vertices, point)
        for first, second in zip(fast, reference, strict=True):
            np.testing.assert_allclose(first, second, rtol=1e-10, atol=2e-12)


@pytest.mark.parametrize("length", [1e-6, 1.0, 1e6])
def test_affine_interior_edge_corner_and_scale(length):
    vertices = length * np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    for query in ([0.3, 0.4, 0.2], [-0.2, 0.3, 0.1], [-0.3, -0.4, -0.2]):
        q = length * np.array(query)
        actual = geometry.q1_closest_point(vertices, q)
        expected = length * np.array(
            [np.clip(query[0], 0, 1), np.clip(query[1], 0, 1), 0]
        )
        np.testing.assert_allclose(actual[2], expected, atol=length * 1e-14)
        assert actual[-1] == pytest.approx(np.linalg.norm(q - expected))


def test_true_warpage_does_not_take_planar_path(monkeypatch):
    original = geometry._q1_closest_point_polynomial
    called = []

    def record(x, q):
        called.append(True)
        return original(x, q)

    monkeypatch.setattr(geometry, "_q1_closest_point_polynomial", record)
    for corner in ([1.0, 1.0, 1e-10], [1.01, 1.0, 1e-10]):
        x = np.array([[0.0, 0, 0], [1, 0, 0], corner, [0, 1, 0]])
        geometry.q1_closest_point(x, [0.3, 0.4, 0.1])
    assert len(called) == 2


def test_nonaffine_planar_fast_path_matches_independent_polynomial():
    rng = np.random.default_rng(632)
    for _ in range(60):
        x = np.array(
            [[0.0, 0, 0], [1, 0, 0], [rng.uniform(0.8, 1.3), 1, 0], [0, 0.9, 0]]
        )
        p = rng.uniform(-0.5, 1.5, 3)
        fast = geometry.q1_closest_point(x, p)
        reference = geometry._q1_closest_point_polynomial(x, p)
        for first, second in zip(fast, reference, strict=True):
            np.testing.assert_allclose(first, second, rtol=1e-10, atol=2e-12)


def test_affine_degeneracy_rejected():
    with pytest.raises(ValueError, match="Degenerate"):
        geometry.q1_closest_point(np.zeros((4, 3)), np.zeros(3))
    with pytest.raises(ValueError, match="Degenerate"):
        geometry.q1_closest_point(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 0, 0]], [0, 0, 0]
        )


def test_nonaffine_edge_inverse_is_accurate_enough_for_search_ties():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [1.37, 1, 0], [0, 0.93, 0]]) + [11, -9, 2]
    for v in np.linspace(0.07, 0.94, 30):
        p = (1 - v) * x[1] + v * x[2]
        uv, basis, point, _, distance = geometry.q1_closest_point(x, p)
        assert np.all((uv >= 0) & (uv <= 1))
        assert distance < 2e-14
        np.testing.assert_allclose(point, p, atol=2e-14, rtol=0)
