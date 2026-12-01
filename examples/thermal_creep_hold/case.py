# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Steady conduction followed by an analytically checked heated creep hold."""
import numpy as np
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, project, solvers, steps, studies, units


def main():
    run = project.current_run()
    temperature_kelvin = 450.
    duration = 2.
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

    solid = models.create(study=studies.creep_solid(), mesh=domain,
                          units=units.n_mm_mpa())
    displacement = solid.field(fields.displacement(domain))
    solid_temperature = solid.field(fields.temperature(domain, value=300.))
    solid.material(constitutive.isotropic_arrhenius_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3.,
        activation_energy=40000., reference_temperature=400.))
    for component, axis in enumerate(("x", "y", "z")):
        solid.fix(displacement, on=mesh.face(domain, axis=axis, value=0., tag=3+component),
                  component=component)
    solid.traction((100., 0., 0.), on=right)
    stage = solid.stage("heated-hold", inherit_model_loads=True)
    stage.predefine(solid_temperature, temperature, method="interpolate")
    with stage.field_transaction(displacement=displacement):
        step = solid.step(
            target=displacement, temperature=solid_temperature, configuration=stage,
            duration=duration, incrementation=steps.fixed(8), progress=False,
            solver_options=solvers.newton(relative_tolerance=1.e-10, absolute_tolerance=1.e-9))
        result = step.solve_result(output=run.artifact("results.xdmf"))
    expected = duration*1.e-4*np.exp(40000./8.31446261815324*(1./400.-1./temperature_kelvin))
    np.testing.assert_allclose(temperature.value.x.array, temperature_kelvin, atol=1.e-10)
    np.testing.assert_allclose(step.state.creep_strain.values[:, 0, 0], expected,
                               rtol=1.e-8, atol=1.e-12)
    np.testing.assert_allclose(step.state.stress.values[:, 0, 0], 100., rtol=0., atol=1.e-7)
    result.metadata["analytical_reference"] = {
        "kind": "steady uniform conduction and constant-stress Arrhenius creep",
        "temperature_K": temperature_kelvin,
        "axial_stress_MPa": 100.,
        "duration_s": duration,
        "axial_creep_strain": float(expected),
        "scope": "One-way steady-temperature handoff; zero thermal expansion; synthetic verification material.",
    }
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
