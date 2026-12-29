# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Heat a sealed body or cool an initial sine mode on a unit square/cube."""
from pathlib import Path

import numpy as np
from mpi4py import MPI

from agentfem import constitutive, expressions, fields, mesh, models, project, results, studies, units

CELL = "hexahedron"
DT = .01


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    dim = 3 if CELL in ("hexahedron", "tetrahedron") else 2
    factory = mesh.cuboid if dim == 3 else mesh.rectangle
    domain = factory((0.,) * dim, (1.,) * dim, (6,) * dim, cell_type=CELL)
    study = studies.transient_heat_transfer(dimension=dim)
    model = models.create(study=study, mesh=domain, name="transient", units=units.si())
    temperature = model.field(fields.temperature(domain, value=300.))
    model.material(constitutive.thermoelastic(
        young=1., poisson=.3, density=4., thermal_expansion=0., conductivity=2.,
        specific_heat=2., reference_temperature=300.))
    if CELL in ("triangle", "tetrahedron"):
        model.heat_source(120.)
    else:
        mode = " * ".join(f"sin(pi*{axis})" for axis in "xyz"[:dim])
        expressions.interpolate(temperature, "300 + 10 * " + mode)
        exterior = mesh.boundary(domain, lambda x: np.any(
            np.isclose(x[:dim], 0.) | np.isclose(x[:dim], 1.), axis=0),
            name="exterior", tag=1)
        model.prescribed_temperature(temperature, 300., on=exterior)
    step = model.step(target=temperature, dt=DT, steps=5, output=run.artifact("temperature.xdmf"),
                      save_every=1, progress=False)
    result = step.solve_result(history=(results.probe_history(
        "center_temperature", at=(.5,) * dim, unit="K"),))
    run.publish(result, comm=MPI.COMM_WORLD)


if __name__ == "__main__":
    main()
