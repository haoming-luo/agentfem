# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Collective nonmatching transfer of continuous nodal snapshots."""

import basix.ufl
import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import fields, steps

COMM = MPI.COMM_WORLD


def square(n, *, upper=1.0, comm=COMM):
    return mesh.create_rectangle(
        comm, ((0.0, 0.0), (upper, upper)), (n, n), cell_type=mesh.CellType.triangle
    )


def triangles(points, cells, comm=COMM):
    from dolfinx import graph

    def distribute(comm, parts, types, block):
        # The two crack-side elements deliberately share no graph edge.
        # Give the sides different owners rather than calling ParMETIS.
        n = (
            block.num_nodes
            if hasattr(block, "num_nodes")
            else sum(b.size // 3 for b in block)
        )
        owners = graph.adjacencylist(np.arange(n, dtype=np.int32)[:, None] % parts)
        return getattr(owners, "_cpp_object", owners)

    cells = np.array(cells, dtype=np.int64)
    points = np.array(points, dtype=np.float64)
    element = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    return mesh.create_mesh(
        comm,
        cells if comm.rank == 0 else cells[:0],
        element,
        points if comm.rank == 0 else points[:0],
        partitioner=distribute if comm.size > 1 else None,
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("degree", [1, 2])
def test_nodal_snapshots_commute_with_affine_or_quadratic_field(dim, vector, degree):
    def domain(n):
        return square(n) if dim == 2 else mesh.create_unit_cube(COMM, n, n, n)

    def profile(x):
        q = 1 + x[0] ** degree - 0.3 * x[1]
        if dim == 3:
            q += 0.15 * x[2]
        return np.stack([q * (i + 1) for i in range(dim)]) if vector else q

    field = fields.displacement if vector else fields.temperature
    a, b = field(domain(3), degree=degree), field(domain(5), degree=3 - degree)
    a.value.interpolate(profile)
    a.value.x.scatter_forward()
    b.value.x.array[:] = 42.0
    expected = fields.empty_like(b)
    expected.function.interpolate(profile)
    expected.x.scatter_forward()
    plan = fields.nodal_transfer(a, target=b)
    info = plan.summary()
    assert all(i == info for i in COMM.allgather(info))
    assert info["source_layout"] != info["target_layout"]
    assert info["checked_points"] > 0 and info["max_reference_violation"] <= 1e-12
    result = plan.apply()
    assert result.function_space is b.space
    np.testing.assert_allclose(result.x.array, expected.x.array, rtol=0, atol=2e-13)
    np.testing.assert_array_equal(b.value.x.array, 42.0)
    a.value.x.array[:] *= 3
    again = plan.apply()
    np.testing.assert_allclose(again.x.array, 3 * expected.x.array, rtol=0, atol=5e-13)
    np.testing.assert_allclose(result.x.array, expected.x.array, rtol=0, atol=2e-13)
    stage = steps.engineering_step("explicit")
    stage.predefine(b, result)
    stage.apply_predefined_fields()
    np.testing.assert_array_equal(b.value.x.array, result.x.array)


def test_domain_restriction_and_no_extension():
    a = fields.temperature(square(6), value=2.0)
    b = fields.temperature(square(4, upper=0.73), value=-1.0)
    result = fields.nodal_transfer(a, target=b).apply()
    np.testing.assert_allclose(result.x.array, 2.0)
    with pytest.raises((ValueError, RuntimeError), match="outside"):
        fields.nodal_transfer(b, target=a)
    np.testing.assert_array_equal(a.value.x.array, 2.0)
    np.testing.assert_array_equal(b.value.x.array, -1.0)


def test_empty_source_or_target_partition_without_missing_values():
    single = triangles([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)])
    refined = fields.temperature(square(5, upper=0.4), value=16.0)
    coarse = fields.temperature(single, value=5.0)
    first = fields.nodal_transfer(coarse, target=refined).apply()
    np.testing.assert_allclose(first.x.array, 5.0)
    all_points = fields.temperature(square(4), value=9.0)
    second = fields.nodal_transfer(all_points, target=coarse).apply()
    np.testing.assert_allclose(second.x.array, 9.0)


def test_same_mesh_rejects_degenerate_cells_and_accepts_changed_degree():
    a = square(3)
    source = fields.temperature(a, degree=1, value=4.0)
    target = fields.temperature(a, degree=2, value=18.0)
    out = fields.nodal_transfer(source, target=target).apply()
    np.testing.assert_allclose(out.x.array, 4.0)
    if COMM.rank == 0:
        cells = a.geometry.dofmaps[0]
        a.geometry.x[cells[0, 1]] = a.geometry.x[cells[0, 0]]
    with pytest.raises((ValueError, RuntimeError), match="Degenerate"):
        fields.nodal_transfer(source, target=target)


def test_ghost_values_are_not_source_data_and_are_not_modified():
    a = fields.temperature(square(6), value=7.0)
    b = fields.temperature(square(5), value=-1.0)
    n = a.space.dofmap.index_map.size_local
    a.value.x.array[n:] = np.nan
    result = fields.nodal_transfer(a, target=b).apply()
    np.testing.assert_allclose(result.x.array, 7.0)
    assert np.isnan(a.value.x.array[n:]).all()


def test_candidate_in_cell_box_is_not_proof_of_coverage():
    # All four points fall in the source bounding box but (1,1) is
    # outside x+y<=1. Some DOLFINx builds return an owner for this point.
    a = triangles([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], comm=MPI.COMM_SELF)
    b = square(1, comm=MPI.COMM_SELF)
    with pytest.raises(ValueError, match="outside"):
        fields.nodal_transfer(fields.temperature(a), target=fields.temperature(b))


def test_coincident_traces_rejected_even_if_locally_unique():
    a = triangles(
        [(0, 0), (1, 0), (0, 1), (-0.0, 1), (1, 0), (1, 1)], [(0, 1, 2), (3, 4, 5)]
    )
    source = fields.temperature(a)
    target = fields.temperature(square(4))
    for x, y in ((source, target), (target, source)):
        with pytest.raises((RuntimeError, ValueError), match="coincident"):
            fields.nodal_transfer(x, target=y)


@pytest.mark.parametrize("moved", ["source", "target"])
def test_plan_rejects_coordinate_changes_and_rank_local_nonfinite(moved):
    a = fields.temperature(square(4), value=2.0)
    b = fields.temperature(square(6), value=17.0)
    plan = fields.nodal_transfer(a, target=b)
    if COMM.rank == 0:
        a.value.x.array[0] = np.nan
    with pytest.raises((ValueError, RuntimeError), match="non-finite"):
        plan.apply()
    a.value.x.array[:] = 3.0
    np.testing.assert_allclose(plan.apply().x.array, 3.0)
    if COMM.rank == 0:
        (a if moved == "source" else b).space.mesh.geometry.x[0, 0] += 0.01
    with pytest.raises((ValueError, RuntimeError), match="changed"):
        plan.apply()
    np.testing.assert_array_equal(b.value.x.array, 17.0)


def test_no_implicit_component_conversion_or_dg_smoothing():
    source = fields.temperature(square(3))
    target = square(4)
    with pytest.raises((ValueError, RuntimeError), match="shape"):
        fields.nodal_transfer(source, target=fields.displacement(target))
    dg = fem.Function(fem.functionspace(target, ("DG", 1)))
    with pytest.raises((ValueError, RuntimeError), match="continuous"):
        fields.nodal_transfer(dg, target=source)
    with pytest.raises((ValueError, RuntimeError), match="continuous"):
        fields.nodal_transfer(fields.displacement(target).value.sub(0), target=source)
    with pytest.raises((ValueError, RuntimeError), match="simplex"):
        other = mesh.create_unit_square(
            COMM, 2, 2, cell_type=mesh.CellType.quadrilateral
        )
        fields.nodal_transfer(source, target=fields.temperature(other))
