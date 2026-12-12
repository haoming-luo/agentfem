# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Norton fixed-strain relaxation, MPa/mm/s; independent continuous solution."""
import numpy as np
from mpi4py import MPI
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, project, units


def main():
    run = project.current_run()
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         comm=MPI.COMM_WORLD, cell_type="tetrahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = model.field(fields.displacement(domain))
    model.material(constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-4,
        reference_stress=100., stress_exponent=3.))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component, value=0.)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4),
              component=0, value=.001)
    # Exact elastic preload at t=0: sigma_xx=200 MPa, other stresses zero.
    # The following creep step starts after loading, not from an undeformed cube.
    u.value.interpolate(lambda x: np.asarray((.001*x[0], -.0003*x[1], -.0003*x[2])))
    u.value.x.scatter_forward()
    step = model.step(target=u, duration=2., incrementation=steps.fixed(64),
                      progress=False, solver_options=solvers.newton(
                          relative_tolerance=1.e-10, absolute_tolerance=1.e-9))
    result = step.solve_result(output=run.artifact("results.xdmf"))
    times = np.linspace(0., 2., 65)
    stress = np.array([200.] + [f.generalized_reaction / .001 for f in step.energy_history])
    exact = (200.**-2 + 2*(200000.*1.e-4/100.**3)*times)**-.5
    error = float(np.max(np.abs(stress-exact))/200.)
    if error >= .01:
        raise RuntimeError(f"Relaxation reference failed: normalized error {error}")
    result.add_history("axial_stress", times, stress, unit="MPa", abscissa_unit="s")
    result.add_history("analytical_stress", times, exact, unit="MPa", abscissa_unit="s")
    result.metadata["reference_check"] = {"normalization_MPa": 200.,
        "maximum_relative_error": error, "tolerance": .01}
    run.publish(result, comm=MPI.COMM_WORLD)
    return result


if __name__ == "__main__":
    main()
