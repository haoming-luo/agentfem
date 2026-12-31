# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Distinct cell selections may reuse marker numbers, including on empty ranks."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, materials, mesh, models, operators, results, studies


def _strip():
    return mesh.rectangle(
        (0., 0.), (1., 1.), (8, 1), cell_type="quadrilateral", comm=MPI.COMM_WORLD
    )


@pytest.fixture(params=["partition", "same_tag", "different_tags"])
def layers(request):
    domain = _strip()
    left = mesh.layer("x", upper=.5)
    right = mesh.layer("x", lower=.5)
    if request.param == "partition":
        pair = mesh.partition_cells(domain, left=left, right=right)
        return domain, pair.left, pair.right
    return (
        domain,
        mesh.cells(domain, name="left", where=left, tag=1),
        mesh.cells(domain, name="right", where=right, tag=1 if request.param == "same_tag" else 2),
    )


def test_two_conductors_with_end_film(layers):
    domain, left, right = layers
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    T = model.field(fields.temperature(domain, value=300.))
    model.material(materials.ThermalConductivity(1.), region=left)
    model.material(materials.ThermalConductivity(4.), region=right)
    model.prescribed_temperature(T, 300., on=mesh.face(domain, axis="x", value=0.))
    model.convection(on=mesh.face(domain, axis="x", value=1.), coefficient=2., ambient_temperature=400.)
    step = model.step(target=T)
    step.solve()

    # Resistances of the two half-length bars and the external film in series.
    influx = 100. / (.5 / 1. + .5 / 4. + 1. / 2.)
    points, values = results.nodal_values(T)
    x = points[:, 0]
    expected = 300. + influx * (np.minimum(x, .5) + np.maximum(x - .5, 0.) / 4.)
    assert operators.heat_power(step) == pytest.approx(influx, rel=0., abs=1.e-9)
    np.testing.assert_allclose(values[:, 0], expected, rtol=0., atol=1.e-9)


def test_two_elastic_layers_in_tension(layers):
    domain, left, right = layers
    study = studies.static_solid(dimension=2, assumption="plane_stress")
    model = models.create(study=study, mesh=domain)
    u = model.field(fields.displacement(domain))
    for region, young in ((left, 1.), (right, 4.)):
        model.material(constitutive.isotropic_elastic(young=young, poisson=0., density=1.),
                       region=region)
    clamp = mesh.face(domain, axis="x", value=0.)
    model.fix(u, on=clamp)
    model.traction((.04, 0.), on=mesh.face(domain, axis="x", value=1.))
    step = model.step(target=u)
    step.solve()

    # Uniform stress; axial strain drops from .04 to .01 at the interface.
    points, values = results.nodal_values(u)
    x = points[:, 0]
    axial = np.where(x <= .5, .04 * x, .02 + .01 * (x - .5))
    force = results.reaction_resultant(step.problem, on=clamp)
    np.testing.assert_allclose(force, (-.04, 0.), rtol=0., atol=1.e-12)
    np.testing.assert_allclose(values[:, 0], axial, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(values[:, 1], 0., rtol=0., atol=1.e-12)


def test_overlapping_volume_sources_add_on_top_of_uniform_heating():
    domain = _strip()
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    T = model.field(fields.temperature(domain, degree=2, value=300.))
    model.material(materials.ThermalConductivity(1.))
    model.prescribed_temperature(T, 300., on=mesh.face(domain, axis="x", value=0.))
    half = mesh.cells(domain, name="half", where=mesh.layer("x", upper=.5))
    # Only one cell globally, so at least one rank owns no cells of this source in MPI.
    tip = mesh.cells(domain, name="tip", where=mesh.layer("x", upper=.125))
    model.heat_source(2., target=T, name="uniform")
    model.heat_source(4., target=T, name="half", measure=half.measure)
    model.heat_source(8., target=T, name="tip", measure=tip.measure)
    step = model.step(target=T)
    step.solve()

    # -T'' = q on [0, width], zero gradient beyond. Q2 is exact on this grid.
    points, values = results.nodal_values(T)
    expected = np.full(len(points), 300.)
    for width, q in ((1., 2.), (.5, 4.), (.125, 8.)):
        z = np.minimum(points[:, 0], width)
        expected += q * z * (width - .5 * z)
    assert operators.heat_power(step) == pytest.approx(5., rel=0., abs=1.e-9)
    np.testing.assert_allclose(values[:, 0], expected, rtol=0., atol=1.e-9)
