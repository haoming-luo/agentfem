# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent pressure, work and stability controls on affine meshes."""
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import (constitutive, constraints, elements, fields, mesh, operators,
                      problems, results, studies)

PLANE = studies.static_solid(dimension=2, assumption="plane_strain")
MAT = constitutive.isotropic_elastic(young=1500., poisson=.4999, density=1.)


def grid(cell="triangle"):
    return mesh.rectangle((0., 0.), (1., 1.), (3, 3), cell_type=cell, comm=MPI.COMM_SELF)


def continuous(domain, degree):
    return fields.displacement_pressure(domain, displacement_degree=degree,
                                        pressure_degree=1, pressure_family="CG")


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("traction", [-2., 3.])
def test_uniform_biaxial_plane_strain(degree, traction, tmp_path):
    d = grid()
    up = continuous(d, degree)
    K = operators.mixed_elastic_stiffness(up, MAT, study=PLANE)
    u = up.displacement
    bcs = [constraints.fixed(u, components=i, on=lambda x, i=i: np.isclose(x[i], 0.))
           for i in (0, 1)]
    F = operators.from_ufl(traction*ufl.dot(u.test, ufl.FacetNormal(d))*ufl.ds, name="F")
    solution = problems.linear_system(K, F, unknown=up, constraints=bcs).solve_result()
    U, P = solution.field("U"), solution.field("P")
    strain = traction*(1+MAT.poisson)*(1-2*MAT.poisson)/MAT.young
    np.testing.assert_allclose(results.sample_points(U, np.array([[1., 1.]])), strain,
                               rtol=1.e-7, atol=1.e-13)
    # sigma_zz = nu*(sigma_xx+sigma_yy). P is NOT the in-plane mean.
    np.testing.assert_allclose(P.x.array, -2*(1+MAT.poisson)*traction/3, atol=1.e-8)
    export = results.write_result_fields(solution, tmp_path/"pair.xdmf")
    assert export.warp_compatible and set(export.field_names) == {"U", "P"}


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_independent_projection_and_work(cell, tmp_path):
    d = grid(cell)
    A = np.array([[1.2, .27], [-.23, .89]])
    d.geometry.x[:, :2] = d.geometry.x[:, :2] @ A.T
    tri = cell == "triangle"
    u = fields.displacement(d, **({"degree": 2} if tri else
                                 {"element": elements.quad8_displacement_element()}))

    def polynomial(x):
        r, s = np.linalg.solve(A, x[:2])
        return np.array([r*r + (0 if tri else r*r*s), r*s + (0 if tri else r*s*s)])

    u.value.interpolate(polynomial)
    x, div = results.sample_quadrature(ufl.div(u.value), degree=4)
    dilation = operators.projected_dilatation(u)
    _, projected = results.sample_quadrature(dilation, degree=4)
    recovered = results.project(dilation)
    assert recovered.function_space.mesh is d
    result = results.SimulationResult(name="same_mesh")
    result.add_field("U", u.value)
    result.add_field("ProjectedField", recovered, location="cells")
    out = results.write_result_fields(result, tmp_path/"projected.xdmf")
    assert out.warp_compatible and len(out.field_names) == 2
    _, eps = results.sample_quadrature(ufl.sym(ufl.grad(u.value)), degree=4)
    _, weights = elements.reference_quadrature(cell, {"quadrature_degree": 4})
    _, actual_means = results.sample_quadrature(recovered, degree=1)
    np.testing.assert_allclose(actual_means[:, 0], projected@weights/sum(weights), atol=1.e-10)
    for pts, raw, actual in zip(x, div, projected, strict=True):
        X = np.ones((len(raw), 1))
        if not tri:
            X = np.column_stack((X, pts[:, :2]))
        coeff = np.linalg.solve(X.T@(weights[:, None]*X), X.T@(weights*raw))
        np.testing.assert_allclose(actual, X@coeff, atol=1.e-12)
    K = operators.elastic_stiffness(u, MAT, study=PLANE, mean_dilatation="in_plane")
    matrix = fem.assemble_matrix(fem.form(K.expression)).to_dense()
    assert np.count_nonzero(abs(np.linalg.eigvalsh(matrix)) < 1.e-7) == 3
    energy = (2*MAT.mu*((eps**2).sum(axis=(-2, -1))-div**2/2)
              + (MAT.lambda_+MAT.mu)*projected**2)
    expected = (energy@weights).mean()*np.linalg.det(A)/sum(weights)
    np.testing.assert_allclose(u.value.x.array@matrix@u.value.x.array, expected, rtol=1.e-10)


def test_explicit_scope():
    d = grid()
    with pytest.raises(TypeError, match="CG"):
        operators.mixed_elastic_stiffness(fields.displacement_pressure(d), MAT, study=PLANE)
    with pytest.raises(ValueError, match="plane_strain"):
        operators.mixed_elastic_stiffness(continuous(d, 1), MAT,
            study=studies.static_solid(dimension=2, assumption="plane_stress"))
    with pytest.raises(ValueError, match="T6"):
        operators.elastic_stiffness(fields.displacement(d), MAT, study=PLANE,
                                    mean_dilatation="in_plane")
    q = grid("quadrilateral")
    with pytest.raises(ValueError, match="triangles"):
        operators.mixed_elastic_stiffness(continuous(q, 1), MAT, study=PLANE)
    q.geometry.x[0, 0] += .01
    with pytest.raises((ValueError, RuntimeError), match="affine"):
        operators.projected_dilatation(fields.displacement(q, element=elements.quad8_displacement_element()))
