# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Mixed heat exchange on separately selected facets, including empty MPI partitions."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, fields, materials, mesh, models, studies


@pytest.mark.parametrize("transient", [False, True, "enthalpy"])
def test_separate_faces_and_additive_flux(transient):
    # Steady T = 300 + 10x. Left convection removes 10, right adds 10.
    # An additional inward flux cancels a second convection on the right.
    g = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (8, 4), cell_type="quadrilateral", comm=MPI.COMM_WORLD
    )
    study = (
        studies.transient_heat_transfer if transient else studies.steady_heat_transfer
    )
    m = models.create(study=study(dimension=2), mesh=g)
    t = m.field(fields.temperature(g, value=300.0))
    t.value.interpolate(lambda x: 300.0 + 10.0 * x[0])
    t.value.x.scatter_forward()
    law, conductivity = constitutive.thermoelastic, 1.0
    if transient == "enthalpy":
        law = constitutive.temperature_dependent_thermoelastic
        conductivity = materials.temperature_property(
            [280.0, 330.0], [1.0, 1.0], extrapolation="constant"
        )
    m.material(
        law(
            young=1.0e9,
            poisson=0.3,
            density=1.0,
            thermal_expansion=0.0,
            conductivity=conductivity,
            specific_heat=1.0,
            reference_temperature=300.0,
        )
    )
    left = mesh.face(g, axis="x", value=0.0)
    right = mesh.face(g, axis="x", value=1.0)
    m.convection(on=left, coefficient=2.0, ambient_temperature=295.0)
    m.convection(on=right, coefficient=5.0, ambient_temperature=312.0)
    m.convection(on=right, coefficient=1.0, ambient_temperature=300.0)
    m.heat_flux(10.0, on=right)
    step = m.step(
        target=t, **(dict(dt=0.125, steps=4, progress=False) if transient else {})
    )
    step.solve()
    x = t.space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(t.value.x.array, 300.0 + 10.0 * x, rtol=0, atol=1.0e-9)
    assert m.boundary_models[0].location is left and m.loads[0].location is right


def test_overlapping_cooling_and_time_dependent_loads():
    g = mesh.rectangle((0.0, 0.0), (1.0, 1.0), (8, 4), comm=MPI.COMM_WORLD)
    m = models.create(study=studies.transient_heat_transfer(dimension=2), mesh=g)
    t = m.field(fields.temperature(g, value=300.0))
    m.material(
        constitutive.thermoelastic(
            young=1.0e9,
            poisson=0.3,
            density=1.0,
            thermal_expansion=0.0,
            conductivity=1.0,
            specific_heat=1.0,
            reference_temperature=300.0,
        )
    )
    sides = mesh.boundary(g, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0))
    right = mesh.face(g, axis="x", value=1.0)
    m.convection(on=sides, coefficient=2.0, ambient_temperature=300.0)
    # Ramp on just one side. Changing ambient and flux cancel exactly.
    m.convection(
        on=right,
        coefficient=3.0,
        ambient_temperature=amplitudes.sine(1.0, 0.5, offset=300.0),
    )
    m.heat_flux(-3.0, on=right, amplitude=amplitudes.sine(1.0, 0.5))
    m.step(target=t, dt=0.125, steps=4, progress=False).solve()
    np.testing.assert_allclose(t.value.x.array, 300.0, rtol=0, atol=1.0e-9)


def test_nafems_t4_two_separate_convection_surfaces():
    """The DOLFINx forms must consume both surface terms, even with equal tag ids."""
    from agentfem import results

    domain = mesh.rectangle(
        (0.0, 0.0), (0.6, 1.0), (12, 20), comm=MPI.COMM_SELF, cell_type="quadrilateral"
    )
    m = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    t = m.field(fields.temperature(domain, degree=2, value=273.15))
    m.material(
        constitutive.thermoelastic(
            young=1.0e9,
            poisson=0.3,
            density=1.0,
            thermal_expansion=0.0,
            conductivity=52.0,
            specific_heat=1.0,
            reference_temperature=273.15,
        )
    )
    m.prescribed_temperature(t, 373.15, on=mesh.face(domain, axis="y", value=0.0))
    for axis, value in (("x", 0.6), ("y", 1.0)):
        m.convection(
            on=mesh.face(domain, axis=axis, value=value),
            coefficient=750.0,
            ambient_temperature=273.15,
        )
    m.step(target=t).solve()
    # Independent series value, see validation/thermal_accuracy/reference.py.
    assert results.probe(t.value, at=(0.6, 0.2)) - 273.15 == pytest.approx(
        18.25375654, abs=0.005
    )
