# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend-owned quadrature layout agrees with cell-wise indexing, also MPI."""

import numpy as np
import pytest
from dolfinx import mesh
from mpi4py import MPI

from agentfem.constitutive.quadrature import QuadratureField


@pytest.mark.parametrize("shape", [(), (6,), (3, 3)])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("cell", [mesh.CellType.tetrahedron, mesh.CellType.hexahedron])
def test_bulk_layout_matches_backend_cell_dofs(shape, degree, cell):
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 3, 2, 2, cell_type=cell)
    field = QuadratureField.create(
        domain, name="history", degree=degree, value_shape=shape
    )
    V = field.function.function_space
    cell_map = domain.topology.index_map(3)
    n = cell_map.size_local + cell_map.num_ghosts
    assert field.point_count == n * len(field.points)
    assert field.point_count == len(field.values)
    expected = np.concatenate(
        [
            (
                np.asarray(V.dofmap.cell_dofs(c), dtype=np.int64)[:, None] * V.dofmap.bs
                + np.arange(V.dofmap.bs)
            ).ravel()
            for c in range(n)
        ]
    )
    actual = field._array_indices()
    np.testing.assert_array_equal(actual, expected)
    assert not actual.flags.writeable
    assert field._array_indices() is actual

    # Distinct rank-local values are scattered first; compare with the actual
    # ghosted backend array, not an assumption about local cell numbering.
    field.function.x.array[:] = (
        np.arange(field.function.x.array.size) + 10000 * MPI.COMM_WORLD.rank
    )
    field.function.x.scatter_forward()
    np.testing.assert_array_equal(
        field.values.ravel(), field.function.x.array[expected]
    )
    original = field.values.copy()
    field.assign(original)
    np.testing.assert_array_equal(field.values, original)


@pytest.mark.parametrize("blocks", [1, 2])
def test_material_state_vectors_remain_detached_and_schema_ordered(blocks):
    from agentfem.constitutive.quadrature import MaterialQuadratureState
    from agentfem.constitutive.user_material import MaterialStateSchema, MaterialStateVariable

    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 2, 1, 1,
                                   cell_type=mesh.CellType.hexahedron)
    schema = MaterialStateSchema("packed-history", tuple(
        MaterialStateVariable(f"block{i}", shape=(3,)) for i in range(blocks)))
    state = MaterialQuadratureState.create(domain, schema, degree=1)
    count = len(state.reference_field.values)
    expected = np.arange(count * schema.size, dtype=float).reshape(count, schema.size)
    state.assign_trial_state_vectors(expected)
    state.commit()
    packed = state.committed_state_vectors()
    np.testing.assert_array_equal(packed, expected)
    packed[:] = -123
    np.testing.assert_array_equal(state.committed_state_vectors(), expected)
    trial = state.trial_state_vectors()
    trial[:] = -456
    np.testing.assert_array_equal(state.trial_state_vectors(), expected)


@pytest.mark.parametrize("shape", [(), (8,), (3, 3), (3, 3, 3, 3)])
def test_ordered_fields_keep_strided_assignment_and_detached_reads_without_indices(shape):
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 2, 2, 1, cell_type=mesh.CellType.hexahedron)
    field = QuadratureField.create(domain, name="packed", degree=2, value_shape=shape)
    width, n = field.component_count, field.point_count
    packet = np.arange(n * (width + 7), dtype=np.float64).reshape(n, -1)
    columns = packet[::-1, 3:3+width].reshape((n, *shape))
    assert not columns.flags.c_contiguous
    field.assign(columns)
    before = field.values
    np.testing.assert_array_equal(before, columns)
    assert not np.shares_memory(before, field.function.x.array)
    assert not np.shares_memory(before, packet)
    # An overlapping source (including a reversed view) must observe pre-write values.
    field.assign(field.function.x.array[::-1])
    np.testing.assert_array_equal(field.values.ravel(), before.ravel()[::-1])
    assert field._in_cell_order() and field._array_indices_cache is None
    indices = field._array_indices()
    np.testing.assert_array_equal(indices, np.arange(n*width))
    assert field._array_indices() is indices and not indices.flags.writeable


def test_native_cell_permutation_detected_before_first_assignment():
    from types import SimpleNamespace

    dofs = np.array([[2, 0], [3, 1]], dtype=np.int32)
    index_map = SimpleNamespace(size_local=1, num_ghosts=1)
    mesh = SimpleNamespace(topology=SimpleNamespace(dim=3, index_map=lambda d: index_map))
    space = SimpleNamespace(mesh=mesh, dofmap=SimpleNamespace(bs=3, list=dofs))
    scattered = []
    vector = SimpleNamespace(array=np.zeros(12), scatter_forward=lambda: scattered.append(1))
    fn = SimpleNamespace(function_space=space, x=vector)
    field = QuadratureField(fn, np.zeros((2, 3)), np.ones(2), (3,))
    old = np.arange(20.).reshape(4, 5)[:, 1:4]
    field.assign(old)
    assert scattered == [1] and not field._in_cell_order()
    np.testing.assert_array_equal(vector.array.reshape(-1, 3), old[[1, 3, 0, 2]])
    np.testing.assert_array_equal(field.values, old)
    assert not np.shares_memory(field.values, vector.array)
    # The gradient exchange writes only the owned cells, including an aliased input.
    incoming = vector.array.reshape(-1, 3)[:2]
    expected = incoming.copy()
    field._write_cell_prefix(incoming)
    np.testing.assert_array_equal(field.values[:2], expected)
    np.testing.assert_array_equal(field.values[2:], old[2:])
    assert scattered == [1, 1]
