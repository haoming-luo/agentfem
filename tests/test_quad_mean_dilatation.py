# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the condensed pressure term independently of any benchmark."""
import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import constitutive, fields, operators, studies


def stiffness(u, material, study, selective):
    form = operators.elastic_stiffness(u, material, study=study, mean_dilatation=selective)
    return fem.assemble_matrix(fem.form(form.expression)).to_dense()


def test_distorted_quad_mean_and_modes():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.quadrilateral)
    x, y, _ = domain.geometry.x.T
    x += .35*x*y
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    u = fields.displacement(domain)
    mat = constitutive.isotropic_elastic(young=100., poisson=.499, density=1.)
    K = stiffness(u, mat, study, True)
    # Condense a single independent DG0 pressure unknown.
    dx = ufl.dx(domain=domain, degree=5)
    area = fem.assemble_scalar(fem.form(1*dx))
    g = fem.assemble_vector(fem.form(ufl.div(u.test)*dx)).array.copy()
    def dev(v):
        a = ufl.sym(ufl.grad(v))
        return ufl.dev(ufl.as_tensor([[a[0,0], a[0,1], 0.],
                                     [a[1,0], a[1,1], 0.], [0., 0., 0.]]))
    expr = 2*mat.mu*ufl.inner(dev(u.trial),dev(u.test))*ufl.dx(degree=2)
    dev_K = fem.assemble_matrix(fem.form(expr)).to_dense()
    ref = dev_K + np.outer(g, g)*mat.young/(3*(1-2*mat.poisson)*area)
    np.testing.assert_allclose(K, ref, atol=1.e-9)
    spectrum = np.linalg.eigvalsh(K)
    assert max(abs(spectrum[:3])) < 1.e-9 and spectrum[3] > 1.
    u.value.interpolate(lambda x: np.array([x[0]*x[1], 0.*x[1]]))
    v = u.value.x.array
    assert v@K@v < v@stiffness(u, mat, study, False)@v


def test_inplane_trace_projection_energy():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.quadrilateral)
    mat = constitutive.isotropic_elastic(young=100., poisson=.499, density=1.)
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    u = fields.displacement(domain)
    u.value.interpolate(lambda x: np.array([x[0]*x[1], 0.*x[1]]))
    v = u.value.x.array
    K = stiffness(u, mat, study, "in_plane")
    # Integral eps:eps = 1/2, integral trace^2 = 1/3, mean trace = 1/2.
    expected = 2*mat.mu*(.5-1/6) + mat.mu/(1-2*mat.poisson)/4
    assert v@K@v == pytest.approx(expected)


def test_public_hex_route_and_unsupported_kinematics():
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, cell_type=mesh.CellType.hexahedron)
    mat = constitutive.isotropic_elastic(young=100., poisson=.499, density=1.)
    K = stiffness(fields.displacement(domain), mat, studies.static_solid(dimension=3), True)
    assert np.count_nonzero(np.linalg.eigvalsh(K) > 1.e-8) == 18
    with pytest.raises(ValueError):
        stiffness(fields.displacement(domain), mat, studies.static_solid(dimension=3), "in_plane")
    quad = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.quadrilateral)
    with pytest.raises(ValueError, match="plane_strain"):
        stiffness(fields.displacement(quad), mat, studies.static_solid(
            dimension=2, assumption="plane_stress"), True)
    with pytest.raises(ValueError, match="Q1"):
        stiffness(fields.displacement(quad,degree=2), mat, studies.static_solid(
            dimension=2, assumption="plane_strain"), True)
