# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Norton fixed-strain relaxation, MPa/mm/s; independent continuous solution."""
import numpy as np
from mpi4py import MPI
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, project, units


def main():
    run = project.current_run(comm=MPI.COMM_WORLD)
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         comm=MPI.COMM_WORLD, cell_type="tetrahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = model.field(fields.displacement(domain))
    young, poisson, axial = 200000., .3, .001
    coefficient, reference, duration = 1.e-4, 100., 2.
    initial = young * axial
    material = constitutive.isotropic_power_law(
        young=young, poisson=poisson, density=1., coefficient=coefficient,
        reference_stress=reference, stress_exponent=3.)
    model.material(material)
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component, value=0.)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4),
              component=0, value=axial)
    # Exact elastic preload at t=0: sigma_xx=E*axial, other stresses zero.
    # The following creep step starts after loading, not from an undeformed cube.
    u.value.interpolate(lambda x: axial*np.asarray((x[0], -poisson*x[1], -poisson*x[2])))
    u.value.x.scatter_forward()
    step = model.step(target=u, duration=duration, incrementation=steps.fixed(64),
                      progress=False, solver_options=solvers.newton(
                          relative_tolerance=1.e-10, absolute_tolerance=1.e-9))
    result = step.solve_result(output=run.artifact("results.xdmf"))
    times = np.array([0.] + [frame.time for frame in step.energy_history])
    stress = np.array([initial] + [f.generalized_reaction / axial for f in step.energy_history])
    # Continuous closed form, independent of the global backward-Euler solve.
    exact = np.array([material.creep.relaxation_stress(
        initial_stress=initial, young=young, time=t) for t in times])
    error = float(np.max(np.abs(stress-exact))/initial)
    if error >= .01:
        raise RuntimeError(f"Relaxation reference failed: normalized error {error}")
    result.add_history("axial_stress", times, stress, unit="MPa", abscissa_unit="s")
    result.add_history("analytical_stress", times, exact, unit="MPa", abscissa_unit="s")
    result.metadata["reference_check"] = {"normalization_MPa": initial,
        "maximum_relative_error": error, "tolerance": .01}
    run.publish(result, comm=MPI.COMM_WORLD)
    return result


if __name__ == "__main__":
    main()
