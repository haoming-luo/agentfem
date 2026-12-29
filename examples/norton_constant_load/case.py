# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Constant-load Norton patch: MPa, seconds, unit-cube length convention."""
import numpy as np
from agentfem import constitutive, fields, mesh, models, solvers, steps, studies, project, units, verification


RATE, TRACTION, REFERENCE, EXPONENT, DURATION = 1.e-4, 100., 100., 3., 2.


def make_step(count, coefficient=RATE, *, traction=TRACTION, reference=REFERENCE,
              exponent=EXPONENT, duration=DURATION):
    from mpi4py import MPI

    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         comm=MPI.COMM_SELF, cell_type="tetrahedron")
    model = models.create(study=studies.creep_solid(), mesh=domain, units=units.n_mm_mpa())
    u = model.field(fields.displacement(domain))
    material = model.material(constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=coefficient,
        reference_stress=reference, stress_exponent=exponent))
    for component, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=component+1),
                  component=component, value=0.)
    model.traction((traction, 0., 0.), on=mesh.face(domain, axis="x", value=1., tag=4))
    return model.step(target=u, material=material, duration=duration,
                      incrementation=steps.fixed(count), progress=False,
                      solver_options=solvers.newton(relative_tolerance=1.e-10,
                                                    absolute_tolerance=1.e-9))


def main(*, coefficient=RATE, traction=TRACTION, reference=REFERENCE,
         exponent=EXPONENT, duration=DURATION):
    if min(traction, reference, duration, coefficient, exponent) <= 0:
        raise ValueError("This comparison requires constant uniaxial tension and positive inputs.")
    run = project.current_run()
    step = make_step(8, coefficient, traction=traction, reference=reference,
                     exponent=exponent, duration=duration)
    result = step.solve_result(output=run.artifact("results.xdmf"))

    # Associated incompressible flow under constant uniaxial stress.
    axial = duration * coefficient * (traction / reference)**exponent
    expected = np.diag([axial, -.5*axial, -.5*axial])
    strain = step.state.creep_strain.values
    stress = step.state.stress.values[:, 0, 0]
    reference_check = verification.report(
        verification.VerificationClaim.compare(
            name="creep_tensor", observable="creep_strain", actual=strain,
            expected=np.broadcast_to(expected, strain.shape),
            relative_tolerance=1.e-8, absolute_tolerance=1.e-12,
            reference="Norton uniaxial flow, transverse creep = -axial/2."),
        verification.VerificationClaim.compare(
            name="axial_equilibrium", observable="stress_xx", actual=stress,
            expected=np.full_like(stress, traction), absolute_tolerance=1.e-7,
            reference="Axial stress equals applied traction in MPa."))
    result.add_quantity("axial_creep_strain", float(strain[:, 0, 0].mean()), unit="1")
    result.add_verification(reference_check)
    if any(claim.status != "passed" for claim in reference_check.claims):
        raise RuntimeError("Uniaxial Norton comparison failed.")
    run.publish(result)
    return result

if __name__ == "__main__":
    main()
