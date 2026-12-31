# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""An explicit source replaces registered loads, not ambient heat exchange."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, materials, mesh, models, operators, studies
from agentfem.step_providers import StepCapabilityError


def _wall(*, nonlinear=False):
    domain = mesh.rectangle(
        (0., 0.), (1., 1.), (4, 2), cell_type="quadrilateral", comm=MPI.COMM_WORLD
    )
    model = models.create(study=studies.steady_heat_transfer(dimension=2, nonlinear=nonlinear),
                          mesh=domain)
    temperature = model.field(fields.temperature(domain, degree=2, value=300.))
    model.material(materials.ThermalConductivity(2.))
    model.prescribed_temperature(temperature, 300., on=mesh.face(domain, axis="x", value=0.))
    return model, temperature, mesh.face(domain, axis="x", value=1.)


@pytest.mark.parametrize("ambient,source", [(400., 0.), (500., 64.)])
def test_explicit_source_keeps_convection_pair(ambient, source):
    model, temperature, right = _wall()
    model.convection(on=right, coefficient=2., ambient_temperature=ambient)
    # F replaces both registered sources. Neither may be counted again.
    model.heat_source(11., target=temperature)
    model.heat_flux(7., on=right)
    step = model.step(target=temperature, F=operators.heat_source_vector(source, temperature))
    step.solve()

    # -2 T'' = source, T(0) = 300, 2 T'(1) = 2 (ambient - T(1)).
    slope = (ambient - 300.) / 2. + 3. * source / 8.
    x = temperature.space.tabulate_dof_coordinates()[:, 0]
    expected = 300. + slope * x - source * x**2 / 4.
    power = operators.heat_power(step)
    np.testing.assert_allclose(temperature.value.x.array, expected, rtol=0., atol=1.e-9)
    assert power == pytest.approx(2. * slope, rel=0., abs=1.e-9)


def test_nonlinear_steady_heat_still_requires_registered_sources():
    model, temperature, right = _wall(nonlinear=True)
    model.convection(on=right, coefficient=2., ambient_temperature=400.)
    with pytest.raises(StepCapabilityError, match="not explicit K/F"):
        model.step(target=temperature, F=operators.heat_source_vector(0., temperature))
