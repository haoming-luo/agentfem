# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Static nodal work and Abaqus linbending, Table 1. See reference notes."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, fields, mesh, models, results, solvers, studies
from agentfem.constitutive.elasticity import isotropic_elastic


def test_vertex_load_conserves_work_on_shared_nodes():
    # Unequal cells, four incident elements and a second load on the same vertex.
    grid = mesh.mapped_grid(axes=([0., .2, 1.], [0., .7, 1.]), cell_type="quadrilateral")
    m = models.create(mesh=grid, study=studies.static_solid(dimension=2, assumption="plane_stress"))
    u = m.field(fields.displacement(grid))
    m.nodal_force((1., -2.), at=[(.2, .7), (1., 1.)], amplitude=2.)
    m.nodal_force((0., 1.), at=(.2, .7))
    m.body_force((3., 0.))
    f = m.external_force(u).assemble_vector()
    try:
        xy = u.space.tabulate_dof_coordinates()[:u.space.dofmap.index_map.size_local]
        loads = f.array.reshape(-1, 2)
        total = grid.comm.allreduce(loads.sum(axis=0))
        np.testing.assert_allclose(total, (7., -7.), atol=1.e-12, rtol=0.)
        work = grid.comm.allreduce(np.sum(loads * xy[:, :2]))
        assert work == pytest.approx(.2*2 - .7*3 + 2 - 4 + 1.5, abs=1.e-12)
    finally:
        f.destroy()


def cantilever(grid, degree=1):
    dim = grid.geometry.dim
    study = studies.static_solid(dimension=dim, assumption="plane_stress" if dim == 2 else None)
    model = models.create(mesh=grid, study=study)
    u = model.field(fields.displacement(grid, degree=degree))
    model.material(isotropic_elastic(young=1.e8, poisson=0., density=1.))
    model.clamp(u, on=mesh.boundary(grid, lambda x: np.isclose(x[0], 0.)))
    return model, u


def test_end_load_and_reaction():
    grid = mesh.mapped_grid(axes=([0., 1., 2.], [0., 1.]), cell_type="quadrilateral", comm=MPI.COMM_SELF)
    model, u = cantilever(grid)
    model.nodal_force((1., 0.), at=[(2., 0.), (2., 1.)], amplitude=amplitudes.ramp(0., 3.))
    step = model.step(target=u)
    step.solve_result()
    np.testing.assert_allclose(results.external_force_resultant(step.problem), (6., 0.), atol=1.e-12)
    np.testing.assert_allclose(results.reaction_resultant(step.problem), (-6., 0.), atol=1.e-12)
    assert not models.step_capability(model, target=u, options={"F": model.external_force(u)})["supported"]


def test_mid_edge_is_not_a_vertex():
    grid = mesh.mapped_grid(axes=(np.linspace(0., 6., 5), [0., .2]), cell_type="quadrilateral")
    model, u = cantilever(grid, degree=2)
    model.nodal_force((0., -1.), at=(6., .1))
    with pytest.raises(ValueError, match="mesh vertices"):
        model.step(target=u)


def normalized_tip(model, u, points, weights, *, output=None, **options):
    step = model.step(target=u, **options)
    result = step.solve_result(output=output, strict_output=True)
    tip = -results.sample_points(u, points)[:, 1] @ weights
    # The physical end shear is 1 lbf, with unit-thickness scaling only in 2D.
    shear = 100. if model.domain.geometry.dim == 2 else 1.
    assert result.quantity("strain_energy") == pytest.approx(.5*tip*shear, rel=1.e-7)
    assert result.quantity("external_work") == pytest.approx(result.quantity("strain_energy"), rel=1.e-7)
    return tip/.108


@pytest.mark.parametrize("depth,length,expected", [(1, 4, .034), (2, 4, .034), (4, 4, .034), (8, 16, .363)])
def test_cps4_end_shear(depth, length, expected, record_property):
    grid = mesh.mapped_grid(axes=(np.linspace(0, 6, length+1), np.linspace(0, .2, depth+1)),
                            cell_type="quadrilateral", comm=MPI.COMM_SELF)
    model, u = cantilever(grid)
    # The 8x16 deck loads every other node. Plane stress uses force per unit thickness.
    n = min(depth, 4)
    points = [(6., y) for y in np.linspace(0, .2, n+1)]
    weights = np.full(n+1, 1./n)
    weights[[0, -1]] /= 2
    for point, weight in zip(points, weights):
        model.nodal_force((0., -weight/.01), at=point)
    ratio = normalized_tip(model, u, points, weights)
    record_property("tip_ratio", ratio)
    assert ratio == pytest.approx(expected, abs=.0005)


@pytest.mark.parametrize("depth,length,expected", [(1, 4, .035), (2, 4, .034), (4, 4, .034), (8, 16, .364)])
def test_c3d8_end_shear(depth, length, expected, record_property):
    from dataclasses import replace
    import ufl

    # Use Y for depth throughout (the 8x16 deck interchanges Y and Z).
    grid = mesh.mapped_grid(axes=(np.linspace(0, 6, length+1), np.linspace(0, .2, depth+1), [-.01, 0.]),
                            comm=MPI.COMM_SELF)
    model, u = cantilever(grid)
    if depth > 1:
        model.fix(u, on=lambda x: np.isclose(x[2], 0.), component=2)
    levels = [0., .2] if depth in (1, 8) else [0., .1, .2]
    points = [(6., y, z) for y in levels for z in (-.01, 0.)]
    weights = np.full(len(points), .25)
    if len(levels) == 3:
        weights[[0, 1, -2, -1]] /= 2
    for point, weight in zip(points, weights):
        model.nodal_force((0., -weight, 0.), at=point)
    full = normalized_tip(model, u, points, weights)
    record_property("full_tip_ratio", full)
    # Controlled change on rectangular bricks only. Midpoint divergence
    # equals its cell mean here, not on arbitrary trilinear geometry.
    K = model.stiffness(u)
    volume = 1.e8/3 * ufl.div(u.trial)*ufl.div(u.test)
    correction = volume*ufl.dx(degree=1) - volume*ufl.dx(degree=2)
    selective = replace(K, expression=K.expression+correction)
    ratio = normalized_tip(model, u, points, weights, K=selective)
    record_property("selective_tip_ratio", ratio)
    assert ratio == pytest.approx(expected, abs=.0005)
    assert full < ratio < .5


def tet10_strip():
    # Alternate the central tetrahedron's parity so adjacent faces conform.
    # Generate a quadratic mesh from the four vertices and six shared edges.
    import basix
    vertices = [(1.5*i, .2*j, .01*k) for i in range(5) for k in range(2) for j in range(2)]
    points = list(vertices)
    midpoints, cells = {}, []
    edges = basix.topology(basix.CellType.tetrahedron)[1]
    for i in range(4):
        corners = [4*i + j for j in range(8)]
        odd = [j for j in range(8) if (j.bit_count()+i) % 2]
        groups = [odd] + [[j, j^1, j^2, j^4] for j in range(8) if j not in odd]
        for group in groups:
            cell = [corners[j] for j in group]
            for a, b in edges:
                key = tuple(sorted((cell[a], cell[b])))
                if key not in midpoints:
                    midpoints[key] = len(points)
                    points.append(tuple(np.mean([vertices[p] for p in key], axis=0)))
                cell.append(midpoints[key])
            cells.append(cell)
    return mesh.from_arrays(cells=cells, coordinates=points, cell_type="tetrahedron",
                            geometry_degree=2, comm=MPI.COMM_SELF)


def test_c3d10_end_shear(tmp_path, record_property):
    grid = tet10_strip()
    model, u = cantilever(grid, degree=2)
    model.fix(u, on=lambda x: np.isclose(x[2], .005), component=2)
    points = [(6., y, z) for y in (0., .2) for z in (0., .01)]
    model.nodal_force((0., -.25, 0.), at=points)
    output = tmp_path/"results.xdmf"
    # Long, thin tetrahedra: refine the linear solve with LU-preconditioned GMRES.
    solve = solvers.LinearSolverOptions(ksp_type="gmres", pc_type="lu", rtol=1.e-10, max_it=8)
    ratio = normalized_tip(model, u, points, np.full(4, .25), output=output, solver_options=solve)
    record_property("tip_ratio", ratio)
    assert ratio == pytest.approx(.985, abs=.0005)
    pv = pytest.importorskip("pyvista")
    saved = results.read_visualization_frame(output)
    assert (saved.n_points, saved.n_cells) == (77, 20)
    assert np.all(saved.celltypes == pv.CellType.QUADRATIC_TETRA)
    np.testing.assert_allclose(saved.point_data["U"], results.sample_points(u, saved.points),
                               rtol=1.e-8, atol=1.e-10)
    assert "S" in saved.cell_data
    deformed = saved.warp_by_vector("U", factor=1.)
    np.testing.assert_allclose(deformed.points, saved.points + saved.point_data["U"], atol=1.e-10)
    np.testing.assert_array_equal(deformed.cell_data["S"], saved.cell_data["S"])
