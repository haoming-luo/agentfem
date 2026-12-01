# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Solved uniform conduction -> Arrhenius constant-load structural reference.

Uniform end temperatures and insulated side walls give exactly T=T_boundary.
With zero thermal expansion, sigma_xx=100 MPa and the analytic accumulated
Norton strain is dt*A_ref*exp[Q/R*(1/T_ref-1/T)]. No fitted material data.
"""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, units


def build(temperature_kelvin, increments):
    # Interior x-plane temperatures are free: this exercises conduction,
    # rather than merely assigning every nodal temperature as a boundary.
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (2, 1, 1),
                          cell_type="hexahedron", comm=MPI.COMM_SELF)
    left = mesh.face(domain, axis="x", value=0., tag=1)
    right = mesh.face(domain, axis="x", value=1., tag=2)
    heat = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain)
    temperature = heat.field(fields.temperature(domain, value=300.))
    heat.material(constitutive.thermoelastic(
        young=200000., poisson=.3, density=1., thermal_expansion=0.,
        conductivity=1., specific_heat=1., reference_temperature=400.))
    heat.prescribed_temperature(temperature, on=left, value=temperature_kelvin)
    heat.prescribed_temperature(temperature, on=right, value=temperature_kelvin)
    heat.step(target=temperature).solve_result()
    np.testing.assert_allclose(temperature.value.x.array, temperature_kelvin, atol=1.e-10)

    solid = models.create(study=studies.creep_solid(), mesh=domain,
                          units=units.n_mm_mpa())
    displacement = solid.field(fields.displacement(domain))
    target_temperature = solid.field(fields.temperature(domain, value=300.))
    material = solid.material(constitutive.isotropic_arrhenius_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3.,
        activation_energy=40000., reference_temperature=400.))
    for component, axis in enumerate(("x", "y", "z")):
        solid.fix(displacement, on=mesh.face(domain, axis=axis, value=0., tag=3+component),
                  component=component)
    solid.traction((100., 0., 0.), on=right)
    stage = solid.stage("heat-to-creep", inherit_model_loads=True)
    stage.predefine(target_temperature, temperature, method="interpolate")
    with stage.field_transaction(displacement=displacement):
        step = solid.step(
            target=displacement, material=material, temperature=target_temperature,
            configuration=stage, duration=2., incrementation=steps.fixed(increments),
            progress=False, solver_options=solvers.newton(
                relative_tolerance=1.e-10, absolute_tolerance=1.e-9))
    np.testing.assert_allclose(target_temperature.value.x.array, temperature_kelvin, atol=1.e-10)
    return step


@pytest.mark.parametrize("temperature", [400., 450.])
@pytest.mark.parametrize("increments", [4, 8])
def test_solved_heat_arrhenius_creep_matches_exact_hold(temperature, increments):
    step = build(temperature, increments)
    result = step.solve_result()
    rate = 1.e-4 * np.exp(40000./8.31446261815324*(1./400.-1./temperature))
    expected = 2.*rate*np.diag([1., -.5, -.5])
    np.testing.assert_allclose(step.state.creep_strain.values,
        np.broadcast_to(expected, step.state.creep_strain.values.shape), rtol=1.e-8, atol=1.e-12)
    np.testing.assert_allclose(step.state.stress.values,
        np.broadcast_to(np.diag([100., 0., 0.]), step.state.stress.values.shape),
        rtol=0., atol=1.e-7)
    assert result.histories["minimum_creep_temperature"].unit == "K"
    assert result.histories["minimum_creep_temperature"].latest == pytest.approx(temperature)


def test_solved_heat_creep_checkpoint_preserves_accepted_state(tmp_path):
    full = build(450., 8)
    full.solve()
    partial = build(450., 8)
    partial.solve(until=1.)
    checkpoint = partial.save_checkpoint(tmp_path / "heated-hold.npz")
    resumed = build(450., 8)
    resumed.load_checkpoint(checkpoint)
    resumed.solve()
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array, atol=1.e-11)
    np.testing.assert_allclose(resumed.state.creep_strain.values, full.state.creep_strain.values,
                               atol=1.e-12)
