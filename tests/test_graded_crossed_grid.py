# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Axis grading, crossed connectivity and identity before mesh distribution."""

import math

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import mesh, results


def test_piecewise_spacing_follows_signed_direction_and_unique_stations():
    axis = mesh.graded_axis([-2, 0, 1, 3], intervals=[6, 4, 6], arctan=[2, 0, -2])
    assert len(axis) == 17
    np.testing.assert_array_equal(axis[[0, 6, 10, 16]], [-2, 0, 1, 3])
    np.testing.assert_array_equal(np.diff(axis[6:11]), [0.25]*4)
    assert axis[3] == pytest.approx(-2 + 2 * math.atan(1)/math.atan(2))
    assert np.all(np.diff(np.diff(axis[:7])) < 0)
    np.testing.assert_allclose(np.diff(axis[:7]), np.diff(axis[10:])[::-1])
    reversed_axis = mesh.graded_axis([3, 1], intervals=[6], arctan=[2])
    np.testing.assert_allclose(reversed_axis, axis[10:][::-1])


def test_uniform_incremental_spacing_preserves_repeated_addition_at_shared_station():
    increments = mesh.graded_axis([0, 1, 2], intervals=[10, 2], arctan=[0, 0],
                                  uniform="incremental")
    expected = [0.]
    for _ in range(10):
        expected.append(expected[-1] + 0.1)
    np.testing.assert_array_equal(increments, expected + [1.5, 2.])
    assert increments[10] != 1.
    assert mesh.graded_axis([0, 1, 2], intervals=[10, 2])[10] == 1.
    np.testing.assert_array_equal(
        mesh.graded_axis([0, 1], intervals=[10], arctan=[0], uniform="incremental"),
        expected,
    )


def test_power_law_is_distinct_from_signed_arctangent():
    x = mesh.graded_axis([0, 1, 3], [2, 2], bias=["end", "start"], power=3)
    np.testing.assert_array_equal(x, [0., .875, 1., 1.25, 3.])
    y = mesh.graded_axis([0, 1, 3], intervals=[2, 2], arctan=[3, -3])
    assert y[1] == pytest.approx(math.atan(1.5) / math.atan(3.))
    assert y[3] == pytest.approx(3. - 2. * y[1])


@pytest.mark.parametrize("stops,options", [
    ([0, 1, 2], {"intervals": [1]}),
    ([0, 0], {"intervals": [2]}),
    ([2, 1, 3], {"intervals": [1, 1]}),
    ([0, 1], {"intervals": [True]}),
    ([0, 1], {"intervals": [0]}),
    ([0, 1], {"intervals": [1], "uniform": "unknown"}),
    ([0, 1], {"intervals": [2], "arctan": [np.inf]}),
    ([0, 1], {"intervals": [2], "arctan": []}),
    ([0, 1], {"intervals": [2], "arctan": [1.e30]}),
    ([0, 1], {"intervals": [2], "divisions": [2], "bias": ["end"]}),
    ([0, 1], {"intervals": [2], "power": 2.}),
    ([0, 1], {"intervals": [2], "bias": ["start"]}),
    ([0, 1], {"divisions": [2], "bias": ["end"], "arctan": [0]}),
    ([0, 1], {"divisions": [2], "bias": ["uniform"], "uniform": "incremental"}),
    ([1, 0], {"divisions": [2], "bias": ["end"]}),
])
def test_bad_axes_rejected(stops, options):
    with pytest.raises(ValueError):
        mesh.graded_axis(stops, **options)


@pytest.mark.parametrize("order", ["oriented", "edge"])
def test_crossed_grid_input_identity_and_area(order):
    opts = dict(axes=([-1, 0, 3], [0, 2]), cell_type="triangle",
                diagonal="crossed", triangle_order=order)
    xy, triangles = mesh.mapped_grid_arrays(**opts)
    np.testing.assert_array_equal(xy, [[-1, 0], [0, 0], [3, 0], [-1, 2], [0, 2], [3, 2],
                                       [-.5, 1], [1.5, 1]])
    expected = ([[0, 1, 6], [0, 3, 6], [3, 4, 6], [1, 4, 6]] if order == "edge" else
                [[0, 1, 6], [1, 4, 6], [4, 3, 6], [3, 0, 6]])
    np.testing.assert_array_equal(triangles[:4], expected)
    np.testing.assert_array_equal(triangles[4:], np.asarray(expected) + 1)
    a, b, c = xy[triangles].transpose(1, 0, 2)
    signed = np.linalg.det(np.stack([b - a, c - a], axis=-1)) / 2
    if order == "oriented":
        assert np.all(signed > 0)
    np.testing.assert_allclose(np.abs(signed), [0.5]*4 + [1.5]*4)
    domain = mesh.mapped_grid(**opts, comm=MPI.COMM_SELF)
    assert domain.topology.index_map(0).size_global == 8
    assert domain.topology.index_map(2).size_global == 8
    assert results.integral(1., measure=mesh.cell_measure(domain)) == pytest.approx(8.)


def test_crossed_cylinder_maps_centers_together_with_corners():
    angles = np.linspace(0, 2*np.pi, 9)
    xyz, cells = mesh.mapped_grid_arrays(
        axes=(angles, [0, 2]), cell_type="triangle", diagonal="crossed",
        mapping=lambda p: np.vstack((np.cos(p[0]), np.sin(p[0]), p[1])),
    )
    assert xyz.shape == (26, 3) and cells.shape == (32, 3)
    np.testing.assert_allclose(np.linalg.norm(xyz[:, :2], axis=1), 1.)
    np.testing.assert_array_equal(xyz[18:, 2], 1.)
    assert set(cells[-4:].ravel()) == {7, 8, 16, 17, 25}
    a, b, c = xyz[cells].transpose(1, 0, 2)
    assert np.all((a * np.cross(b - a, c - a)).sum(axis=1) > 0)


def test_unsafe_or_unused_edge_order_is_not_silent():
    opts = dict(axes=([0, 1], [0, 1]), cell_type="triangle", triangle_order="edge")
    with pytest.raises(ValueError, match="crossed"):
        mesh.mapped_grid_arrays(**opts)
    with pytest.raises(ValueError, match="orientation"):
        mesh.mapped_grid_arrays(**opts, diagonal="crossed",
                                mapping=lambda p: np.vstack((p, p[0])))


def test_crossed_selection_compacts_corners_before_mapping_and_distribution():
    def stretch(p):
        assert np.all(p[0] >= 1.)
        return np.vstack((2. * p[0], p[1]))

    opts = dict(axes=([0, 1, 2, 4], [0, 2, 3]), cell_type="triangle",
                diagonal="crossed", triangle_order="edge", include=lambda p: p[0] > 1.,
                mapping=stretch)
    xy, cells = mesh.mapped_grid_arrays(**opts)
    assert xy.shape == (13, 2) and cells.shape == (16, 3)
    np.testing.assert_array_equal(xy[9:], [[3., 1.], [6., 1.], [3., 2.5], [6., 2.5]])
    np.testing.assert_array_equal(cells[:, 2], np.repeat(np.arange(9, 13), 4))
    np.testing.assert_array_equal(np.unique(cells), np.arange(13))
    domain = mesh.mapped_grid(**opts)
    assert results.integral(1., measure=mesh.cell_measure(domain)) == pytest.approx(18.)
    geom = domain.geometry
    np.testing.assert_array_equal(geom.x[:, :2], xy[geom.input_global_indices])
    np.testing.assert_array_equal(geom.input_global_indices[geom.dofmaps[0]],
                                  cells[domain.topology.original_cell_index])
