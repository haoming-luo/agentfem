# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Adiabatic Arrhenius feedback through the ordinary Model/Step workflow."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from agentfem import constitutive, fields, mesh, models, project, results, solvers, steps, studies, units


def adiabatic_rise(initial, activation, unheated_rise):
    """Integrate the reciprocal Arrhenius multiplier at constant stress."""
    if initial <= 0 or unheated_rise <= 0 or activation < 0:
        raise ValueError("Reference requires positive kelvin and creep heating, and Q >= 0.")
    def reciprocal(rise):
        return np.exp(-activation / 8.31446261815324 * rise / initial / (initial + rise))
    def balance(rise):
        return quad(reciprocal, 0., rise)[0] - unheated_rise
    if balance(initial) < 0:
        raise ValueError("Reference exceeds the fixture's temperature range [T0, 2 T0].")
    return brentq(balance, 0., initial)


def main():
    run = project.current_run()
    initial, stress, duration, fraction = 400., 1.e8, 2., .9  # K, Pa, s, heat fraction
    young, nu, density, heat_capacity = 2.e11, .3, 4000., 10.
    coefficient, stress_scale, exponent, activation = 1.e-3, 1.e8, 3., 40000.
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1), cell_type="hexahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    temperature = model.field(fields.temperature(domain, value=initial))
    properties = constitutive.thermoelastic(young=young, poisson=nu, density=density,
        thermal_expansion=0., conductivity=10., specific_heat=heat_capacity, reference_temperature=initial)
    model.material(constitutive.isotropic_arrhenius_power_law(elastic=properties,
        coefficient=coefficient, reference_stress=stress_scale, stress_exponent=exponent,
        reference_temperature=initial, activation_energy=activation))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1), component=component)
    model.traction((stress, 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=4))
    # Initially equilibrated elastic preload; the physical clock starts here.
    u.value.interpolate(lambda x: stress/young * np.asarray((x[0], -nu*x[1], -nu*x[2])))
    step = model.step(target=u, temperature=temperature, heat_fraction=fraction,
        duration=duration, incrementation=steps.fixed(64), progress=False,
        material_points=(results.material_point("center", cell=0),),
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-6))
    result = step.solve_result(output=run.artifact("results.xdmf"), strict_output=True)
    # Independent scalar integral (see README), not a golden solver output.
    rate = coefficient * (stress / stress_scale)**exponent
    rise = adiabatic_rise(initial, activation, fraction * stress * rate * duration / (density * heat_capacity))
    reference_temperature = initial + rise
    error = float(np.max(abs(temperature.value.x.array-reference_temperature))/rise)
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
