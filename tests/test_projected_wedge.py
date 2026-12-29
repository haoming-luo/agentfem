# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check interpolation, B-bar and virtual work without benchmark constants."""

import numpy as np
import pytest
import ufl
from mpi4py import MPI
from agentfem import constitutive, elements, fields, mesh, operators, results, studies


def wedge(warp=0.0):
    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [2.0 + warp, 0.0, 3.0],
            [0.0, 1.0, 3.0],
        ]
    )
    grid = mesh.from_arrays(
        cells=[[0, 1, 2, 3, 4, 5]],
        coordinates=xyz,
        cell_type="prism",
        comm=MPI.COMM_SELF,
    )
    return fields.displacement(grid, element=elements.prism15_displacement_element())


def test_linear_projection_and_shear_work():
    u = wedge()
    grid = u.space.mesh
    assert u.space.tabulate_dof_coordinates().shape == (15, 3)
    # u_z = z*x² -> div = x². On x/2 + y <= 1, L² projection = 1.6x - .4.
    u.value.interpolate(lambda x: np.array([0 * x[0], 0 * x[0], x[2] * x[0] ** 2]))
    x = ufl.SpatialCoordinate(grid)
    d = operators.projected_dilatation(u)
    np.testing.assert_allclose(
        results.quadrature_extrema(d - 1.6 * x[0] + 0.4, grid), 0.0, atol=1.0e-11
    )
    mat = constitutive.isotropic_elastic(young=12.0, poisson=0.25, density=1.0)
    K = operators.elastic_stiffness(
        u, mat, study=studies.static_solid(dimension=3), mean_dilatation=True
    )
    # Volume=3, mean x^4=16/15, mean x² z²=2, mean projected divergence squared=76/75.
    expected = 3 * (9.6 * (2 / 3 * 16 / 15 + 4) + 8 * 76 / 75)
    assert operators.quadratic_form(K, u.value) == pytest.approx(expected)
    p = operators.stress_work_vector(u.test, -5 * np.eye(3), measure=ufl.dx(degree=4))
    assert operators.dual_product(p, u.value) == pytest.approx(-10.0)


def test_non_affine_projection_rejected():
    with pytest.raises(ValueError, match="affine extrusion"):
        operators.projected_dilatation(wedge(0.1))


def test_connected_wedges_and_panels():
    m = mesh.mapped_grid(
        axes=([0, 1], [0, 1], [0, 1]), cell_type="prism", comm=MPI.COMM_SELF
    )
    u = fields.displacement(m, element=elements.prism15_displacement_element())
    assert len(u.space.tabulate_dof_coordinates()) == 22
    kw = dict(
        center=(1.0, 2.0, -1.0),
        radius=2.0,
        divisions=3,
        comm=MPI.COMM_SELF,
        directions=[(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1), (0, 1, 0), (0, 1, 1)],
    )
    m = mesh.spherical_patches(**kw, faces=[[0, 1, 2, 3], [1, 4, 5, 2]])
    assert m.topology.index_map(0).size_global == 28
    np.testing.assert_allclose(np.linalg.norm(m.geometry.x - kw["center"], axis=1), 2.0)
    with pytest.raises(ValueError, match="opposite traversal"):
        mesh.spherical_patches(**kw, faces=[[0, 1, 2, 3], [1, 2, 5, 4]])
    panel = mesh.rectangular_surface(
        (0.0, 0.0, 0.0), (2.0, 4.0, 0.0), (3, 2), diagonal="crossed", comm=MPI.COMM_SELF
    )
    assert panel.topology.index_map(0).size_global == 18
    assert panel.topology.index_map(2).size_global == 24
