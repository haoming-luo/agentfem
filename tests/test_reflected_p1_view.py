# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reflected polar vectors and even/odd cell fields keep independent node IDs."""

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import results


POINTS = np.array([[0, 0], [2, 0], [0, 1], [2, 1]])
TRI = np.array([[0, 1, 2], [2, 1, 3]])


@pytest.mark.parametrize("axis,origin", [(0, 0.), (1, 1.)])
def test_mirror_preserves_input_identity_and_detached_fields(axis, origin):
    view = results.ReflectedP1View(POINTS, TRI, axis=axis, origin=origin, comm=MPI.COMM_SELF)
    values = np.arange(8, dtype=np.uint8).reshape(4, 2)
    vector = view.nodal_vector(values, name="Velocity")
    updated = view.nodal_vector(values*2, name="Velocity")
    expected = np.vstack((values, values)).astype(float)
    expected[4:, axis] *= -1
    cells = np.vstack((TRI, 4 + TRI[:, [1, 0, 2]]))
    original = view.domain.topology.original_cell_index
    actual = vector.x.array.reshape(-1, 2)[vector.function_space.dofmap.list]
    # The mesh may permute local triangle nodes; compare by global input identity.
    geometry = view.domain.geometry
    ids = geometry.input_global_indices[geometry.dofmaps[0]]
    np.testing.assert_array_equal(np.sort(ids, axis=1), np.sort(cells[original], axis=1))
    np.testing.assert_array_equal(actual, expected[ids])
    np.testing.assert_array_equal(updated.x.array, vector.x.array*2)
    positions = np.vstack((POINTS, POINTS)).astype(float)
    positions[4:, axis] = 2*origin - POINTS[:, axis]
    np.testing.assert_array_equal(geometry.x[:, :2], positions[geometry.input_global_indices])
    even = view.cell_scalar([4, 9], name="normal")
    odd = view.cell_scalar(np.array([4, 9], dtype=np.uint8), name="shear", parity=-1)
    for field, values in [(even, [4, 9, 4, 9]), (odd, [4, 9, -4, -9])]:
        indices = field.function_space.dofmap.list[:, 0]
        np.testing.assert_array_equal(field.x.array[indices], np.array(values)[original])


def test_opening_serializes_as_separate_faces_with_true_deformation(tmp_path):
    view = results.ReflectedP1View(POINTS, TRI, comm=MPI.COMM_SELF)
    path = tmp_path / "fields.xdmf"
    with results.UnifiedXDMFTimeSeries(path, deformation_scale=1.) as out:
        for t in (0., 1.):
            out.write_fields(
                t,
                view.nodal_vector(np.tile([0., t*.125], (4, 1)), name="Displacement"),
                view.nodal_vector(np.tile([1., .125], (4, 1)), name="Velocity"),
                view.cell_scalar([t, 3*t], name="Shear", parity=-1),
            )
    with h5py.File(path.with_suffix(".h5")) as f:
        tri = f["Mesh/Topology"][:]
        start = f["Frames/0000/Geometry"][:]
        final = f["Frames/0001/Geometry"][:]
        # VTK point coordinates come from basis tabulation, not raw input rows.
        tol = 8 * np.finfo(float).eps
        interface = np.abs(start[:, 1]) < tol
        assert start.shape == (8, 3) and interface.sum() == 4
        np.testing.assert_allclose(np.sort(final[interface, 1]), [-.125, -.125, .125, .125],
                                   atol=tol, rtol=0)
        np.testing.assert_allclose(final - start, f["Frames/0001/Point/U"][:], atol=tol, rtol=0)
        np.testing.assert_array_equal(f["Frames/0001/Point/Velocity"][:, 0], 1.)
        centroids = start[tri].mean(axis=1)
        expected = np.sign(centroids[:, 1]) * np.where(centroids[:, 0] < 1., 1., 3.)
        np.testing.assert_array_equal(f["Frames/0001/Cell/Shear"][:].ravel(), expected)
        np.testing.assert_array_equal(f["Frames/0000/Cell/Shear"][:], 0.)


@pytest.mark.parametrize("options", [
    {"axis": 2}, {"axis": True}, {"origin": .5}, {"origin": np.nan},
    {"cells": [[0, 1, 2]]}, {"cells": [[0, 1, 2], [1, 3, 4]]},
    {"cells": [[0, 0, 2], [1, 2, 3]]}, {"coordinates": POINTS.astype(complex)},
])
def test_invalid_reflection_geometry_declined(options):
    args = dict(coordinates=POINTS, cells=TRI, comm=MPI.COMM_SELF)
    with pytest.raises(ValueError):
        results.ReflectedP1View(**{**args, **options})


def test_bad_shapes_parity_and_unavailable_values_rejected():
    view = results.ReflectedP1View(POINTS, TRI, comm=MPI.COMM_SELF)
    for parity in (True, 0, 2, 1j):
        with pytest.raises(ValueError, match="parity"):
            view.cell_scalar([3., 5.], name="xy", parity=parity)
    for bad in ([1], [1, np.nan], [[1], [3]], np.ma.array([0, 1], mask=[True, False])):
        with pytest.raises(ValueError):
            view.cell_scalar(bad, name="stress")
    for bad in (np.zeros((4, 3)), np.full((4, 2), np.inf)):
        with pytest.raises(ValueError):
            view.nodal_vector(bad, name="Velocity")
    with pytest.raises(ValueError):
        view.nodal_vector(np.zeros((4, 2)), name=" ")
