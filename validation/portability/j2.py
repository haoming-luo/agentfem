# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Uniaxial loading, complete unloading, reloading and a second release (SI)."""
from pathlib import Path
import numpy as np
from agentfem import amplitudes, constitutive, fields, mesh, models, project, solvers, steps, studies, units

CELL = "hexahedron"
CONTROL = "extension"


def specimen(*, divisions=(3, 2, 2)):
    domain = mesh.cuboid((0., 0., 0.), (1., .2, .1), divisions, cell_type=CELL)
    study = studies.static_solid(dimension=3, nonlinear=True)
    model = models.create(study=study, mesh=domain, units=units.si())
    u = model.field(fields.displacement(domain))
    model.material(constitutive.J2LinearIsotropicHardening(
        young=200.e9, poisson=.30, yield_stress=200.e6, hardening_modulus=10.e9))
    for i, axis in enumerate(("x", "y", "z")):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0., tag=i+1), component=i)
    end = mesh.face(domain, axis="x", value=1., tag=11)
    if CONTROL == "extension":
        values = np.array([0., .0005, .001, .00205, .001, .00205, .0031, .00255, .002])
        model.fix(u, on=end, component=0, value=values.max())
    else:
        values = np.array([0., 100., 200., 210., 0., 210., 220., 110., 0.]) * 1.e6
        model.traction((values.max(), 0., 0.), on=end)
    path = amplitudes.tabular(np.linspace(0., 1., len(values)), values / values.max())
    return model.step(target=u, amplitude=path, incrementation=steps.fixed(8), progress=False,
                      solver_options=solvers.newton(relative_tolerance=1.e-11, absolute_tolerance=1.e-7))


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    step = specimen()
    result = step.solve_result(output=run.artifact("fields.xdmf"), strict_output=True)
    run.publish(result)
    return result


if __name__ == "__main__":
    main()
