# SPDX-License-Identifier: Apache-2.0
"""Heat a cylinder from inside, then solve for thermal stress at fixed axial strain (SI)."""
from math import pi
import numpy as np
from mpi4py import MPI
from agentfem import constitutive, eigenstrains, fields, mesh, models, project, results, studies, units
from agentfem.benchmarks.thermal_cylinder import assess_thermal_cylinder


def simulate(output, *, inner_temperature=400., outer_temperature=300., radial_cells=16,
             angular_cells=64, comm=MPI.COMM_WORLD):
    ri, ro, young, nu, alpha = .5, .7, 200.e9, .3, 1.e-5
    def mapping(p):
        radius, angle, z = p
        return np.asarray((radius*np.cos(angle), radius*np.sin(angle), z))

    domain = mesh.mapped_grid(
        axes=(np.linspace(ri, ro, 2*radial_cells+1),
              np.linspace(0., pi/2., 2*angular_cells+1), np.linspace(0., 1., 3)),
        mapping=mapping, cell_type='hexahedron', geometry_degree=2, comm=comm)
    inner = mesh.boundary(domain, lambda x: np.isclose(np.hypot(x[0], x[1]), ri), name='inner', tag=1)
    outer = mesh.boundary(domain, lambda x: np.isclose(np.hypot(x[0], x[1]), ro), name='outer', tag=2)
    material = constitutive.thermoelastic(young=young, poisson=nu, density=1.,
        thermal_expansion=alpha, conductivity=1., specific_heat=1., reference_temperature=outer_temperature)
    heat = models.create(study=studies.steady_heat_transfer(dimension=3), mesh=domain, units=units.si())
    temperature = heat.field(fields.temperature(domain, degree=2, value=outer_temperature))
    heat.material(material)
    heat.prescribed_temperature(temperature, on=inner, value=inner_temperature)
    heat.prescribed_temperature(temperature, on=outer, value=outer_temperature)
    heat.step(target=temperature).solve_result()

    study = studies.static_solid(dimension=3)
    solid = models.create(study=study, mesh=domain, units=units.si())
    u = solid.field(fields.displacement(domain, degree=2))
    target_temperature = solid.field(fields.temperature(domain, degree=2, value=outer_temperature))
    solid.material(material)
    solid.fix(u, on=mesh.face(domain, axis='x', value=0., tag=3), component=0)
    solid.fix(u, on=mesh.face(domain, axis='y', value=0., tag=4), component=1)
    solid.fix(u, on=lambda x: np.ones(x.shape[1], dtype=bool), component=2)
    solid.eigenstrain(eigenstrains.thermal(target_temperature))
    stage = solid.stage('steady-heat-to-solid')
    stage.predefine(target_temperature, temperature, method='interpolate')
    with stage.field_transaction(displacement=u):
        step = solid.step(target=u, configuration=stage)
        result = step.solve_result(
            field_variables=('S', 'E_TOTAL', 'E_EIGEN', 'E_MECH', 'MISES', 'SENER'))
        result.add_field('TEMP', target_temperature.value, unit='K',
                         description='Solved temperature consumed by the solid step.')
        if output is not None:
            results.complete_result(step, result, output=output, strict_output=True)

    evidence = assess_thermal_cylinder(solid,u,target_temperature,material,radii=(ri,ro),
        temperatures=(inner_temperature,outer_temperature),expansion=alpha,young=young,poisson=nu,
        radial_cells=radial_cells,angular_cells=angular_cells)
    result.metadata["thermal_cylinder_reference"] = evidence.as_dict()
    if not evidence.acceptable:
        raise RuntimeError(f"Thermal cylinder outside analytical limits: {evidence.as_dict()}")
    return result


def main():
    run = project.current_run(comm=MPI.COMM_WORLD)
    result = simulate(run.artifact("results.xdmf"))
    run.publish(result, comm=MPI.COMM_WORLD)
    return result


if __name__ == "__main__":
    main()
