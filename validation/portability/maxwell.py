# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Ramp, hold, release and relax a Maxwell solid at constant temperature (SI)."""
from pathlib import Path

from agentfem import amplitudes, constitutive, fields, mesh, models, project, solvers, studies, units

TEMPERATURE = 420.


def specimen():
    domain = mesh.cuboid((0., 0., 0.), (1., .2, .1), (2, 1, 1), cell_type="tetrahedron")
    model = models.create(study=studies.viscoelastic_solid(dimension=3), mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    model.material(constitutive.IsotropicGeneralizedMaxwell.from_prony(
        instantaneous_young_modulus=1.e9, instantaneous_poisson_ratio=.25,
        shear_relaxation_ratios=[.4], bulk_relaxation_ratios=[.4], relaxation_times=[1.],
        shift=constitutive.WLFShift(reference_temperature=400., c1=1., c2=80.)))
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i+1), component=i)
    model.fix(u, on=mesh.face(domain, axis="x", value=1., tag=4), component=0, value=.001)
    load = amplitudes.tabular([0., .5, 1.25, 1.75, 2.], [0., 1., 1., 0., 0.])
    return model.step(target=u, temperature=TEMPERATURE, amplitude=load,
                      duration=2., steps=8, progress=False,
                      solver_options=solvers.newton(relative_tolerance=1.e-12, absolute_tolerance=1.e-8))


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    step = specimen()
    result = step.solve_result(output=run.artifact("fields.xdmf"), strict_output=True)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
