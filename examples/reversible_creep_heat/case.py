# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Restrained creep: dissipative and reversible heat through one ordinary Step."""

import numpy as np
from scipy.integrate import solve_ivp

from agentfem import constitutive, fields, mesh, models, project, results, solvers, steps, studies, units


def main():
    run = project.current_run()
    young, alpha, capacity = 2.e11, 1.e-5, 4.e6
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1), cell_type="hexahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    temperature = model.field(fields.temperature(domain, value=400.))
    elastic = constitutive.thermoelastic(young=young, poisson=.3, density=4000.,
        thermal_expansion=alpha, conductivity=10., specific_heat=capacity/4000.,
        reference_temperature=400.)
    model.material(constitutive.isotropic_power_law(elastic=elastic, coefficient=1.e-3,
        reference_stress=1.e8, stress_exponent=3.))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=.0005)
    # Equilibrated elastic preload, followed by a fixed axial strain and free sides.
    u.value.interpolate(lambda x: np.asarray((.0005*x[0], -.00015*x[1], -.00015*x[2])))
    step = model.step(target=u, temperature=temperature, duration=2., heat_fraction=.9,
        coupling_options={"heat_capacity_basis": "constant_stress"},
        incrementation=steps.fixed(256), progress=False,
        material_points=(results.material_point("center", cell=0),),
        solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-6))
    result = step.solve_result(output=run.artifact("results.xdmf"), strict_output=True)

    # Independent homogeneous reduction; it calls no production material update.
    def reference_rhs(time, state):
        stress, temp = state
        rate = 1.e-3*(stress/1.e8)**3
        temp_rate = (.9*stress*rate+alpha*young*temp*rate)/(capacity-young*alpha**2*temp)
        return (-young*(rate+alpha*temp_rate), temp_rate)

    stress = result.histories["center.S"]
    temp = result.histories["center.TEMP"]
    reference = solve_ivp(reference_rhs, (0.,2.), (1.e8,400.), method="DOP853",
                          t_eval=stress.abscissa, rtol=1.e-12, atol=(1.e-5,1.e-11))
    if not reference.success:
        raise RuntimeError(reference.message)
    np.testing.assert_array_equal(stress.abscissa, temp.abscissa)
    temperature_values = np.asarray(temp.values).reshape(-1)
    errors = {
        "stress": float(np.max(abs(stress.values[:,0,0]-reference.y[0]))/1.e8),
        "temperature_excursion": float(np.max(abs(temperature_values-reference.y[1]))/
                                        np.max(abs(reference.y[1]-400.))),
    }
    if max(errors.values()) >= .01:
        raise RuntimeError(f"Independent thermo-creep reference exceeds 1%: {errors}")
    result.metadata["numerical_reference"] = {
        "kind": "independent restrained uniaxial ODE", "relative_errors": errors,
        "relative_error_limit": .01, "material": "synthetic SI verification material",
    }
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
