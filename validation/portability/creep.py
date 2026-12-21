# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Uniaxial hold: isothermal, solved preheat, insulated or cooled (SI)."""
from pathlib import Path

import numpy as np

from agentfem import constitutive, constraints, fields, mesh, models, project, solvers, steps, studies, units

THERMAL = "adiabatic"


def specimen():
    cooled = THERMAL == "conducting"
    expansion = THERMAL == "expansion"
    length, width, height = (.01, .001, .001) if cooled else (1., .2, .1)
    domain = mesh.cuboid((0., 0., 0.), (length, width, height), (2, 1, 1), cell_type="hexahedron")
    left = mesh.face(domain, axis="x", value=0., tag=1)
    right = mesh.face(domain, axis="x", value=length, tag=4)
    elastic = constitutive.thermoelastic(
        young=200.e9, poisson=.3, density=4000., thermal_expansion=1.e-5 if expansion else 0.,
        conductivity=10., specific_heat=1000. if expansion else 10., reference_temperature=400.)
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    law = dict(elastic=elastic, coefficient=.001, reference_stress=100.e6, stress_exponent=3.)
    if THERMAL == "isothermal":
        model.material(constitutive.isotropic_power_law(**law))
    else:
        model.material(constitutive.isotropic_arrhenius_power_law(
            **law, reference_temperature=400., activation_energy=0. if cooled or expansion else 40000.))
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i+1), component=i)
    model.traction((100.e6, 0., 0.), on=right)
    # Start the hold in equilibrium, after applying the elastic preload.
    u.value.interpolate(lambda x: np.array([.0005*x[0], -.00015*x[1], -.00015*x[2]]))
    settings = dict(target=u, duration=2., incrementation=steps.fixed(8), progress=False,
                    solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-13 * 100.e6 * width * height))
    if THERMAL == "isothermal":
        return model.step(**settings)

    temperature = fields.temperature(domain, value=400.)
    if THERMAL == "heated":
        heat = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain)
        initial = heat.field(fields.temperature(domain, value=400.))
        heat.material(elastic)
        for face in (left, right):
            heat.prescribed_temperature(initial, on=face, value=420.)
        heat.step(target=initial).solve_result()
        stage = model.stage("preheat", inherit_model_loads=True)
        stage.predefine(model.field(temperature), initial, method="interpolate")
        with stage.field_transaction(displacement=u):
            return model.step(**settings, temperature=temperature, configuration=stage)

    ends = tuple(constraints.dirichlet(temperature, on=face, value=400.)
                 for face in (left, right)) if cooled else ()
    coupling = {"heat_capacity_basis": "constant_stress"} if expansion else {}
    return model.step(**settings, temperature=temperature, heat_fraction=.9,
                      thermal_constraints=ends, coupling_options=coupling)


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    step = specimen()
    result = step.solve_result(output=run.artifact("fields.xdmf"), strict_output=True)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
