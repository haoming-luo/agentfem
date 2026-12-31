# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import interfaces
from agentfem import mesh as mesh_api
from test_nonmatching_global import _blocks


@pytest.mark.parametrize("topology", ["tetrahedron", "hexahedron"])
@pytest.mark.parametrize("axis,side", [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])
def test_boundary_trace_outward_orientation_all_faces(topology, axis, side):
    domain = mesh.create_unit_cube(
        MPI.COMM_SELF, 2, 2, 2, cell_type=getattr(mesh.CellType, topology)
    )
    displacement = fem.Function(fem.functionspace(domain, ("Lagrange", 1, (3,))))
    boundary = mesh_api.boundary_region(domain, lambda x: np.isclose(x[axis], side))
    trace, dofs = interfaces.reference_trace_from_boundary(displacement, boundary)
    surface = getattr(trace, "triangulated", trace)
    expected = np.zeros(3)
    expected[axis] = 2 * side - 1
    np.testing.assert_allclose(
        surface.facet_normals,
        np.broadcast_to(expected, surface.facet_normals.shape),
        atol=1e-13,
    )
    np.testing.assert_array_equal(
        trace.vertices, displacement.function_space.tabulate_dof_coordinates()[dofs]
    )
    assert not dofs.flags.writeable


@pytest.mark.parametrize("topology", ["tetrahedron", "hexahedron"])
def test_coincident_nodes_keep_independent_parent_dofs(topology):
    domain = _blocks(1, 2, cell_type=topology)
    space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    displacement = fem.Function(space)
    domain.topology.create_connectivity(2, 3)
    facets = mesh.locate_entities_boundary(domain, 2, lambda x: np.isclose(x[2], 0))
    xyz = space.tabulate_dof_coordinates()
    tags = []
    for facet in facets:
        cell = domain.topology.connectivity(2, 3).links(facet)[0]
        tags.append(2 if xyz[space.dofmap.cell_dofs(cell), 2].mean() > 0 else 1)
    facet_tags = mesh.meshtags(domain, 2, facets, np.array(tags, dtype=np.int32))
    traces = []
    for tag in (1, 2):
        boundary = mesh_api.BoundaryRegion(
            str(tag),
            domain,
            None,
            tag,
            facet_tags,
            ufl.Measure("ds", domain=domain, subdomain_data=facet_tags),
        )
        traces.append(interfaces.reference_trace_from_boundary(displacement, boundary))
    (negative, dn), (positive, dp) = traces
    assert not np.intersect1d(dn, dp).size
    pair = interfaces.pair_reference_traces(negative, positive, tolerance=1e-10)
    np.testing.assert_allclose(pair.weights.sum(), 1)
    assert all(
        side["relative_nodal_measure_error_l2"] < 1e-12
        for side in pair.constant_traction_audit()["sides"].values()
    )


def test_warped_q1_trace_is_explicit_not_silently_triangulated():
    from agentfem._interface_quadrilateral import BilinearReferenceTrace
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    domain.geometry.x[:, 2] += .2*domain.geometry.x[:, 0]*domain.geometry.x[:, 1]
    u = fem.Function(fem.functionspace(domain, ('Lagrange', 1, (3,))))
    top = mesh_api.boundary_region(domain, lambda x: x[2] > .9)
    with pytest.raises(NotImplementedError, match='affine'):
        interfaces.reference_trace_from_boundary(u, top)
    trace, dofs = interfaces.reference_trace_from_boundary(u, top, geometry='bilinear')
    assert isinstance(trace, BilinearReferenceTrace)
    assert trace.quadrilaterals.shape == (1, 4)
    np.testing.assert_array_equal(trace.vertices, u.function_space.tabulate_dof_coordinates()[dofs])
    assert trace.nodal_measures.sum() > 1.


@pytest.mark.parametrize('topology', ('tetrahedron', 'hexahedron'))
@pytest.mark.parametrize('vector', (False, True))
def test_input_identity_mapping_preserves_coincident_nodes(topology, vector):
    from agentfem import spaces
    domain = _blocks(1, 2, cell_type=topology)
    space = fem.functionspace(domain, ('Lagrange', 1, (3,)) if vector else ('Lagrange', 1))
    original = np.asarray(domain.geometry.input_global_indices)
    # Deliberately query backwards; lookup must preserve request order.
    selected = spaces.locate_input_nodes(space, original[::-1])
    xyz = space.tabulate_dof_coordinates()
    np.testing.assert_allclose(xyz[selected], domain.geometry.x[::-1], atol=1e-15)
    assert len(np.unique(selected)) == len(original)
    assert len(np.unique(domain.geometry.x, axis=0)) < len(xyz)  # independent coincident input nodes
    with pytest.raises(ValueError):
        selected.setflags(write=True)
    with pytest.raises(ValueError, match='absent'):
        spaces.locate_input_nodes(space, np.array([original.max()+1]))
    with pytest.raises(ValueError, match='integer'):
        spaces.locate_input_nodes(space, np.array([0.5]))
    higher = fem.functionspace(domain, ('Lagrange', 2))
    with pytest.raises(NotImplementedError, match='P1/Q1'):
        spaces.locate_input_nodes(higher, original)

    # Give coincident nodes distinct values, independent of their coordinates.
    width = 3 if vector else 1
    field = fem.Function(space)
    field.x.array[:] = np.arange(field.x.array.size)
    nodes = spaces.InputNodeMap(space, original[::-1])
    np.testing.assert_array_equal(nodes.blocks, selected)
    expected = field.x.array.reshape(-1, width)[selected]
    np.testing.assert_array_equal(nodes.values(field), expected)
    assert np.unique(nodes.values(field)[:, 0]).size == len(original)


def test_input_node_map_reuses_live_motion_without_aliasing_or_losing_repetitions():
    from agentfem import fields, spaces, state

    xy, cells = mesh_api.mapped_grid_arrays(
        axes=([0., 2., 3.], [0., 1.]), cell_type="triangle", diagonal="crossed",
    )
    domain = mesh_api.from_arrays(coordinates=xy, cells=cells, cell_type="triangle",
                                  comm=MPI.COMM_SELF)
    u = fields.displacement(domain)
    motion = state.second_order_state(u)
    ids = np.array([6, 1, 5, 1])
    expected = xy[ids]
    nodes = spaces.InputNodeMap(u.space, ids)
    ids[:] = 0
    blocks = nodes.blocks
    assert blocks[1] == blocks[3]
    with pytest.raises(ValueError):
        blocks.setflags(write=True)
    blocks.shape = (2, 2)
    assert nodes.blocks.shape == (4,)
    for factor, field in enumerate((motion.u, motion.v, motion.a), start=1):
        fields.unwrap(field).interpolate(lambda p, factor=factor: factor * p[:2])
        np.testing.assert_allclose(nodes.values(field), factor * expected, atol=4.e-15, rtol=0.)
    snapshot = nodes.values(u)
    assert not np.shares_memory(snapshot, u.value.x.array)
    fields.assign(motion.u, 5.)
    np.testing.assert_allclose(snapshot, expected, atol=4.e-15, rtol=0.)
    np.testing.assert_array_equal(nodes.values(u), np.full((4, 2), 5.))


def test_ordered_diagonal_and_prescribed_components_use_the_same_node_map():
    from dataclasses import replace
    from agentfem import constraints, fields, operators, spaces

    xy = np.array([[0., 0.], [2., 0.], [2., 1.], [0., 1.]])
    domain = mesh_api.from_arrays(coordinates=xy, cells=np.array([[0, 1, 2], [2, 3, 0]]),
                                  cell_type="triangle", comm=MPI.COMM_SELF)
    u = fields.displacement(domain)
    mass = operators.LumpedMassOperator.assemble(u.space, density=3.)
    nodes = spaces.InputNodeMap(u.space, [2, 3, 1, 0, 3])
    # Each of the unit-area triangles contributes one to each nodal diagonal.
    expected = np.array([[2., 2.], [1., 1.], [1., 1.], [2., 2.], [1., 1.]])
    np.testing.assert_allclose(nodes.values(mass), expected, rtol=0., atol=2.e-15)
    top = constraints.component_dirichlet(u.space, 1, lambda x: np.isclose(x[1], 1.))
    left = constraints.component_dirichlet(u.space, 0, lambda x: np.isclose(x[0], 0.))
    np.testing.assert_array_equal(nodes.constrained(top, left, top),
                                  [[0, 1], [1, 1], [0, 0], [1, 0], [1, 1]])
    assert not nodes.constrained().any()
    with pytest.raises(ValueError, match="per local"):
        nodes.values(replace(mass, mass=mass.mass[:-1]))
    with pytest.raises(ValueError, match="bound nodal"):
        nodes.values(replace(mass, function_space=u.space.clone()))
    other = constraints.component_dirichlet(u.space.clone(), 0, lambda x: np.isclose(x[0], 0.))
    with pytest.raises(ValueError, match="bound nodal"):
        nodes.constrained(other)


def test_input_node_map_refuses_unrelated_numbering_and_partial_fields():
    from agentfem import fields, spaces

    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2)
    u = fields.displacement(domain)
    nodes = spaces.InputNodeMap(u.space, [0, 1])
    for field in (fields.temperature(domain), fields.displacement(domain),
                  fem.Function(u.space.clone()), u.value.sub(0), u.value.x.array):
        with pytest.raises(ValueError, match="bound nodal space"):
            nodes.values(field)
    for space in (u.space.sub(0), spaces.velocity_pressure_space(domain)):
        with pytest.raises(ValueError, match="full scalar or blocked"):
            spaces.InputNodeMap(space, [0])
    with pytest.raises(NotImplementedError, match="P1/Q1"):
        spaces.InputNodeMap(fem.functionspace(domain, ("DG", 1)), [0])


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="distributed mesh required")
def test_input_node_map_refuses_distributed_mesh():
    from agentfem import spaces

    domain = mesh.create_unit_square(MPI.COMM_WORLD, 3, 3)
    with pytest.raises(NotImplementedError, match="serial"):
        spaces.InputNodeMap(spaces.scalar_space(domain), [0])
