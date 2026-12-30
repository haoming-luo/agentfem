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


@pytest.mark.parametrize("degree", [1, 2])
def test_mixed_si_units_reuse_and_refresh(degree):
    import dolfinx
    if not dolfinx.has_petsc:
        pytest.skip("PETSc factor lifecycle")
    from agentfem import solvers

    # SI stresses; the finite pressure compliance is much smaller than
    # an unscaled default LU pivot tolerance on this mesh.
    E, nu = 2.e11, .499999
    d = mesh.rectangle((0., 0.), (1., 1.), (5, 5),
                       cell_type="triangle", comm=MPI.COMM_SELF)
    pair, K = _pair_and_stiffness(d, degree, E, nu)
    u = pair.displacement
    load = fem.Constant(d, -1.e5)
    F = operators.from_ufl(load * ufl.dot(u.test, ufl.FacetNormal(d))*ufl.ds, name="F")
    bcs = [constraints.fixed(u, components=i, on=lambda x, i=i: np.isclose(x[i], 0.))
           for i in (0, 1)]
    factor = fem.Constant(d, 1.)
    problem = problems.linear_system(K * factor, F, unknown=pair, constraints=bcs,
                                     solver_options=solvers.direct_solver())
    with problem.prepare() as prepared:
        for i, p in enumerate((-1.e5, 2.e5, 0., -3.e5)):
            load.value = p
            if i == 3:
                factor.value = 2.
                prepared.refresh_matrix()
            problem.solve_prepared(prepared)
            P = pair.collapsed_pressure()
            expected = -2*(1+nu)*p/(3.*float(factor.value))
            np.testing.assert_allclose(P.x.array, expected, rtol=1.e-10, atol=1.e-8)
            coords, U = results.nodal_values(pair.collapsed_displacement())
            strain = p*(1+nu)*(1-2*nu)/(E*float(factor.value))
            np.testing.assert_allclose(U, strain*coords, rtol=1.e-8, atol=1.e-18)
        assert prepared.summary()["equilibration"] == "symmetric_diagonal"
        assert prepared.matrix_assembly_count == 2
        old = pair.value.x.array.copy()
        # Simulate a stale factor: an accepted KSP reason alone is insufficient.
        prepared.matrix.scale(2.)
        load.value = 4.e5
        with pytest.raises(RuntimeError, match="residual"):
            problem.solve_prepared(prepared)
        np.testing.assert_array_equal(pair.value.x.array, old)
        factor.value = 0.
        with pytest.raises(ValueError, match="diagonal"):
            prepared.refresh_matrix()
        assert prepared.closed


def test_cancelling_row_must_be_at_roundoff_not_merely_small_relative_to_other_rows():
    from agentfem._linear_roundoff import row_roundoff
    rhs = np.zeros(2)
    action = np.array([2.e5, 1.e-6])
    sizes = np.array([4, 4])
    assert row_roundoff(np.array([4.e-11, 0.]), rhs, action, sizes) < 1.e-15
    for wrong in (np.array([4.e-11, 1.e-17]), np.array([np.nan, 0.])):
        assert np.isinf(row_roundoff(wrong, rhs, action, sizes))
    assert np.isinf(row_roundoff(np.array([1.e-25, 0.]), rhs, rhs, sizes))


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
