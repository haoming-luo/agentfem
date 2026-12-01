# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Adiabatic Arrhenius feedback through the ordinary Model/Step workflow."""

import numpy as np
from agentfem import constitutive, fields, mesh, models, project, results, solvers, steps, studies, units


def main():
    run = project.current_run()
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1), cell_type="hexahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    temperature = model.field(fields.temperature(domain, value=400.))
    properties = constitutive.thermoelastic(young=2.e11, poisson=.3, density=4000.,
        thermal_expansion=0., conductivity=10., specific_heat=10., reference_temperature=400.)
    model.material(constitutive.isotropic_arrhenius_power_law(elastic=properties,
        coefficient=1.e-3, reference_stress=1.e8, stress_exponent=3.,
        reference_temperature=400., activation_energy=40000.))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1), component=component)
    model.traction((1.e8, 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=4))
    # Initially equilibrated elastic preload; the physical clock starts here.
    u.value.interpolate(lambda x: np.asarray((.0005*x[0], -.00015*x[1], -.00015*x[2])))
    step = model.step(target=u, temperature=temperature, heat_fraction=.9,
        duration=2., incrementation=steps.fixed(64), progress=False,
        material_points=(results.material_point("center", cell=0),),
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-6))
    result = step.solve_result(output=run.artifact("results.xdmf"), strict_output=True)
    # Independent scalar integral (see README), not a golden solver output.
    reference_temperature = 404.83211976983273
    error = float(np.max(abs(temperature.value.x.array-reference_temperature))/(reference_temperature-400.))
    if error >= .01:
        raise RuntimeError(f"Adiabatic reference error {error:.6g} exceeds 1%.")
    result.metadata["numerical_reference"] = {
        "kind": "independent integral", "temperature_kelvin": reference_temperature,
        "temperature_rise_relative_error": error, "limit": .01,
        "scope": "synthetic SI verification, not a calibrated engineering material",
    }
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
