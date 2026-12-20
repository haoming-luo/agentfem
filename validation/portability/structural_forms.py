# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build reusable surface and isoparametric solid forms, without case inputs."""
from dolfinx import fem
import numpy as np
import ufl

from agentfem import constitutive, eigenstrains, fields, forms, mesh, operators, studies
from agentfem.constitutive import elasticity
from agentfem.operators.elasticity import eigenstrain_vector
from agentfem.results._thin_structure import _shell_expressions, _SHELL_POINTS
from agentfem.results.projection import _projection_forms, _small_strain_expressions


def projections(domain, expressions, *, family="DG", degree=0):
    for name, expr in expressions.items():
        lhs, rhs, _ = _projection_forms(
            [(expr, ufl.dx(domain=domain))], domain=domain, family=family,
            degree=degree, name=name)
        yield lhs
        yield rhs


def surface_forms():
    domain = mesh.mapped_grid(
        axes=(np.arange(2.),) * 2, cell_type="quadrilateral",
        mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))))
    field = fields.shell(domain)
    op = operators.linear_shell_operator(field.trial, field.test, young=1., poisson=.25,
                                         thickness=1.)
    yield op.expression
    load = fem.Constant(domain, np.ones(3))
    for v in ufl.split(field.test):
        yield forms.boundary_flux_virtual_work(load, v, ufl.ds(1))
    expressions, t = _shell_expressions(field.value, op.metadata)
    for name, xi in _SHELL_POINTS.items():
        expressions[name] = expressions["SF"]/t + 6*xi*expressions["SM"]/t**2
    yield from projections(domain, expressions)


def section_forms():
    import basix
    from agentfem.operators._plastic_shell import _flat_kinematics, _localize, _section_gradient
    from agentfem.kernel._local_gradient import LocalTranslation
    for domain in (
        mesh.rectangular_surface((0., 0., 0.), (1., 1., 0.), (1, 1), diagonal="10-01"),
        mesh.mapped_grid(axes=(np.arange(2.),)*2, cell_type="quadrilateral",
                         mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0])))),
    ):
        state = fields.shell(domain).value
        _, _, _, mid, slope = _flat_kinematics(state)
        gradient = _section_gradient(mid, slope)
        points, _ = basix.make_quadrature(domain.basix_cell(), 2)
        yield gradient, points
        yield _localize(state, LocalTranslation(state).field, gradient), points
        yield ufl.SpatialCoordinate(domain), points
        yield ufl.JacobianDeterminant(domain), points


def curved_domain():
    return mesh.mapped_grid(axes=(np.linspace(0., 1., 3),)*3, cell_type="hexahedron",
                            geometry_degree=2, mapping=lambda x: x)


def thermal_forms(domain, degree):
    study = studies.static_solid(dimension=3)
    u = fields.displacement(domain, degree=degree)
    temperature = fields.temperature(domain, degree=degree)
    mat = constitutive.thermoelastic(young=1., poisson=.25, density=1.,
        thermal_expansion=1., conductivity=1., specific_heat=1., reference_temperature=1.)
    source = eigenstrains.thermal(temperature)
    yield eigenstrain_vector(u, source, mat, study=study).expression
    yield from projections(domain, _small_strain_expressions(
        u.value, mat, study=study, eigenstrains=(source,)))
    import basix
    stress = elasticity.stress(u.value, mat, study=study)
    sigma = stress - elasticity.thermal_expansion_stress(temperature, mat, study=study)
    points, _ = basix.make_quadrature(domain.basix_cell(), 6)
    for expression in (ufl.SpatialCoordinate(domain), ufl.JacobianDeterminant(domain),
                       temperature.value, sigma):
        yield expression, points
    yield from projections(domain, {f"S{i}{j}": stress[i, j] for i, j in np.ndindex((3, 3))
                                    if i <= j}, family="Lagrange", degree=1)
