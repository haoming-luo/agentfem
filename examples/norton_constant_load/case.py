# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Constant-load Norton patch: MPa, seconds, unit-cube length convention."""
import numpy as np
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, project, units

def make_step(count, coefficient=1.e-4):
    from mpi4py import MPI

    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         comm=MPI.COMM_SELF, cell_type="tetrahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = model.field(fields.displacement(domain))
    material = model.material(constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=coefficient,
        reference_stress=100., stress_exponent=3.))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component, value=0.)
    model.traction((100., 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=4))
    return model.step(target=u, material=material, duration=2.,
                      incrementation=steps.fixed(count), progress=False,
                      solver_options=solvers.newton(relative_tolerance=1.e-10,
                                                    absolute_tolerance=1.e-9))



def main():
    run = project.current_run()
    step = make_step(8)
    result = step.solve_result(output=run.artifact("results.xdmf"))
    expected = np.diag([2.e-4, -1.e-4, -1.e-4])
    np.testing.assert_allclose(step.state.creep_strain.values,
        np.broadcast_to(expected, step.state.creep_strain.values.shape),
        rtol=1.e-8, atol=1.e-12)
    np.testing.assert_allclose(step.state.stress.values[:, 0, 0], 100.,
                              rtol=0., atol=1.e-7)
    run.publish(result)
    return result

if __name__ == "__main__":
    main()
