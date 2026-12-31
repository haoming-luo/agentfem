from __future__ import annotations

import basix
import numpy as np
import pytest
import ufl
from basix.ufl import element
from dolfinx import fem
from mpi4py import MPI

from agentfem import mesh


def _reference_domain(cell_name: str):
    cell_type = getattr(basix.CellType, cell_name)
    coordinates = np.asarray(basix.cell.geometry(cell_type), dtype=float)
    coordinate_element = ufl.Mesh(
        element("Lagrange", cell_name, 1, shape=(coordinates.shape[1],))
    )
    return mesh.from_arrays(
        cells=[list(range(coordinates.shape[0]))],
        coordinates=coordinates,
        coordinate_element=coordinate_element,
        comm=MPI.COMM_SELF,
    )


@pytest.mark.parametrize("cell_name", ("prism", "pyramid"))
def test_mixed_facet_topology_passes_conforming_p1_affine_patch(cell_name):
    domain = _reference_domain(cell_name)
    space = fem.functionspace(domain, ("Lagrange", 1))
    solution = fem.Function(space)
    exact_gradient = np.asarray((1.0, 2.0, -0.5))
    solution.interpolate(
        lambda x: x[0] + 2.0 * x[1] - 0.5 * x[2] + 0.25
    )
    exact_gradient_expression = ufl.as_vector(tuple(exact_gradient))
    gradient_difference = ufl.grad(solution) - exact_gradient_expression
    gradient_error = fem.assemble_scalar(
        fem.form(
            ufl.inner(gradient_difference, gradient_difference) * ufl.dx
        )
    )
    trial = ufl.TrialFunction(space)
    test = ufl.TestFunction(space)
    operator = fem.assemble_matrix(
        fem.form(
            (
                ufl.inner(trial, test)
                + ufl.inner(ufl.grad(trial), ufl.grad(test))
            )
            * ufl.dx
        )
    )
    matrix = operator.to_scipy()
    assert gradient_error == pytest.approx(0.0, abs=2.0e-14)
    assert matrix.shape == (space.dofmap.index_map.size_global,) * 2
    assert np.linalg.norm(matrix.data) > 0.0

    topology = mesh.describe_topology_compatibility(cell_name)
    capability = {
        item.name: item for item in topology.capabilities
    }["conforming_p1_patch"]
    assert capability.verified
    assert "affine-gradient" in capability.scope


def test_prism_keeps_product_modes_in_diffusion_and_elasticity():
    """On a right unit prism x*z is a P1 mode, but its gradient is not constant."""
    from agentfem import fields, operators
    from agentfem.materials.properties import ElasticIsotropicProperties

    def matrix(op):
        return fem.assemble_matrix(fem.form(op.expression)).to_scipy().toarray()

    domain = _reference_domain("prism")
    t = fields.temperature(domain)
    t.value.interpolate(lambda x: x[0]*x[2])
    a = matrix(operators.conduction_operator(t, 1.))
    u = t.value.x.array
    # Integral of z² + x² over the unit triangle times [0,1].
    assert u @ a @ u == pytest.approx(1/6 + 1/12, abs=1e-13, rel=0.)
    assert np.linalg.matrix_rank(a, tol=1e-11) == 5
    v = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    d = fem.Function(v)
    d.interpolate(lambda x: np.array([x[0]*x[2], 0*x[0], 0*x[0]]))
    m = ElasticIsotropicProperties("solid", 2., 1., 0.)
    test = ufl.TestFunction(v)
    k = matrix(operators.stiffness_operator(ufl.TrialFunction(v), test, m))
    assert np.linalg.matrix_rank(k, tol=1e-11) == 12
    assert d.x.array @ k @ d.x.array == pytest.approx(2/6 + 1/12, abs=1e-13, rel=0.)
    work = operators.internal_force_vector(d, test, m)
    np.testing.assert_allclose(fem.assemble_vector(fem.form(work.expression)).array,
                               k @ d.x.array, rtol=0., atol=1.e-13)


def test_prism_keeps_conductivity_degree_and_explicit_quadrature():
    from agentfem import fields, operators

    domain = _reference_domain("prism")
    t = fields.temperature(domain)
    t.value.interpolate(lambda x: x[0]*x[2])
    x = ufl.SpatialCoordinate(domain)
    op = operators.conduction_operator(t, x[2]**2)
    a = fem.assemble_matrix(fem.form(op.expression)).to_scipy()
    u = t.value.x.array
    # z² (z² + x²): the conductivity needs two more degrees.
    assert u @ a @ u == pytest.approx(1/10 + 1/36, abs=1e-13, rel=0.)
    for meta in ({"quadrature_degree": 0}, {"quadrature_rule": "custom"},
                 {"tag": "steel"}, {"tag": "steel", "quadrature_rule": "default", "quadrature_degree": -1}):
        dx = ufl.dx(7, domain=domain, metadata=meta)
        integrand, = operators.conduction_operator(t, 1., measure=dx).expression.integrals()
        assert integrand.subdomain_id() == 7
        assert integrand.metadata() == ({**meta, "quadrature_degree": 2}
                                         if "tag" in meta else meta)


def test_linear_prism_partition_preserves_quality_and_affine_patch():
    if MPI.COMM_WORLD.size < 2:
        pytest.skip("distributed prism evidence requires at least two MPI ranks")
    rank = MPI.COMM_WORLD.rank
    if rank == 0:
        base = [(i / 2.0, j / 2.0) for j in range(3) for i in range(3)]
        coordinates = np.asarray(
            [(x, y, z) for z in (0.0, 1.0) for x, y in base],
            dtype=float,
        )
        cells = []
        for j in range(2):
            for i in range(2):
                lower_left = j * 3 + i
                lower_right = lower_left + 1
                upper_left = (j + 1) * 3 + i
                upper_right = upper_left + 1
                cells.extend(
                    (
                        (
                            lower_left,
                            lower_right,
                            upper_right,
                            lower_left + 9,
                            lower_right + 9,
                            upper_right + 9,
                        ),
                        (
                            lower_left,
                            upper_right,
                            upper_left,
                            lower_left + 9,
                            upper_right + 9,
                            upper_left + 9,
                        ),
                    )
                )
        cells = np.asarray(cells, dtype=np.int64)
    else:
        coordinates = np.empty((0, 3), dtype=float)
        cells = np.empty((0, 6), dtype=np.int64)

    coordinate_element = ufl.Mesh(
        element("Lagrange", "prism", 1, shape=(3,))
    )
    domain = mesh.from_arrays(
        cells=cells,
        coordinates=coordinates,
        coordinate_element=coordinate_element,
        comm=MPI.COMM_WORLD,
    )
    cell_map = domain.topology.index_map(domain.topology.dim)
    quality = mesh.audit_quality(domain, threshold=0.6, strict=True)
    space = fem.functionspace(domain, ("Lagrange", 1))
    solution = fem.Function(space)
    solution.interpolate(
        lambda x: x[0] + 2.0 * x[1] - 0.5 * x[2] + 0.25
    )
    difference = ufl.grad(solution) - ufl.as_vector((1.0, 2.0, -0.5))
    local_error = fem.assemble_scalar(
        fem.form(ufl.inner(difference, difference) * ufl.dx)
    )
    global_error = MPI.COMM_WORLD.allreduce(local_error, op=MPI.SUM)

    assert cell_map.size_global == 8
    assert cell_map.size_local > 0
    assert quality.acceptable
    assert quality.minimum > 0.7
    assert global_error == pytest.approx(0.0, abs=5.0e-14)
    assert mesh.describe_topology_compatibility("prism").release_ready
