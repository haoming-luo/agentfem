# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Finite-compressibility controls independent of incompressible-limit targets."""
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import constitutive, constraints, fields, mesh, operators, problems, results, studies


def _pair_and_stiffness(domain, degree, young, nu):
    pair = fields.displacement_pressure(
        domain, displacement_degree=degree, pressure_degree=1, pressure_family="CG"
    )
    material = constitutive.isotropic_elastic(young=young, poisson=nu, density=1.)
    study = studies.static_solid(dimension=2, assumption="plane_strain")
    return pair, operators.mixed_elastic_stiffness(pair, material, study=study)


def test_quadratic_patch_with_finite_bulk_compliance():
    # Length in m, stresses in MPa. The traction field is self-equilibrated.
    length, young, nu, p, k = 100., 2.e5, .485, .1, .0002
    domain = mesh.rectangle((0., 0.), (length, length), (3, 3),
                            cell_type="triangle", comm=MPI.COMM_SELF)
    x, y = ufl.SpatialCoordinate(domain)
    stress = ufl.as_matrix(((-p - k*x, k*y), (k*y, -p + k*x)))
    traction = stress * ufl.FacetNormal(domain)

    def solve(*, hold_left):
        # Start each support configuration from its own zero mixed field.
        pair, K = _pair_and_stiffness(domain, 2, young, nu)
        u = pair.displacement
        bcs = [
            constraints.fixed(u, components=1, on=lambda z: np.isclose(z[1], 0.)),
            constraints.fixed(u, components=0, on=lambda z: np.all(np.isclose(z[:2], 0.), axis=0)),
        ]
        if hold_left:
            bcs.append(constraints.fixed(u, components=1, on=lambda z: np.isclose(z[0], 0.)))
        F = operators.from_ufl(ufl.dot(traction, u.test)*ufl.ds, name="F")
        return problems.linear_system(K, F, unknown=pair, constraints=bcs).solve_result()

    free = solve(hold_left=False)
    U, P = free.field("U"), free.field("P")
    r, s = U.function_space.tabulate_dof_coordinates()[:, :2].T
    a = (1+nu)*(1-2*nu)*p/young
    b = k*(1+nu)/(2*young)
    exact = np.column_stack((b*(s*s - r*r) - a*r, 2*b*r*s - a*s))
    np.testing.assert_allclose(U.x.array.reshape(-1, 2), exact, rtol=1.e-9, atol=1.e-14)
    # Pressure is minus the 3D mean, including sigma_zz = -2*nu*p.
    np.testing.assert_allclose(P.x.array, 2*(1+nu)*p/3, rtol=1.e-9, atol=0.)

    # A vertical restraint on the left conflicts with uy(0,y) = -a*y.
    held = solve(hold_left=True)
    points = np.array([[0., length], [length, length]])
    uy = results.sample_points(held.field("U"), points)[:, 1]
    assert uy[0] == pytest.approx(0., abs=1.e-14)
    corner = 2*b*length**2 - a*length
    assert uy[1] < corner and uy[1] != pytest.approx(corner, rel=1.e-9, abs=1.e-14)


@pytest.mark.parametrize("degree", [1, 2])
def test_pressure_block_against_triangle_moments(degree):
    # A skew triangle of area 3; every pressure DOF permutation is equivalent.
    domain = mesh.from_arrays(coordinates=np.array([[0., 0.], [3., 0.], [1., 2.]]),
                              cells=np.array([[0, 1, 2]]), cell_type="triangle", comm=MPI.COMM_SELF)
    area, young, nu = 3., 1500., .4999
    pair, K = _pair_and_stiffness(domain, degree, young, nu)
    matrix = fem.assemble_matrix(fem.form(K.expression)).to_dense()
    ids = pair.pressure.space.dofmap.cell_dofs(0)
    block = matrix[np.ix_(ids, ids)]
    mass = area*(np.eye(3)+np.ones((3, 3)))/12
    compliance = 3*(1-2*nu)/young
    # Integral of squared P1 fluctuations = A/36 times the sum of squared edge jumps.
    variance = area*(3*np.eye(3)-np.ones((3, 3)))/36
    stabilization = (1+nu)/young*variance if degree == 1 else 0.
    np.testing.assert_allclose(block, -compliance*mass - stabilization, rtol=1.e-11, atol=1.e-16)
    np.testing.assert_allclose(block.sum(axis=1), -compliance*area/3, rtol=1.e-10, atol=1.e-16)
