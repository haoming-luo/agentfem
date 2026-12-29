# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Uniform tension in a block or plane-stress strip. SI, unit depth in 2D."""
from pathlib import Path

import numpy as np
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, project, studies, units

CELL = "hexahedron"
DEGREE = 1


def main():
    run = project.current_run(project_root=Path(__file__).resolve().parent)
    solid = CELL in ("hexahedron", "tetrahedron")
    dim = 3 if solid else 2
    study = studies.static_solid(dimension=dim, assumption=None if solid else "plane_stress")
    factory = mesh.cuboid if solid else mesh.rectangle
    domain = factory((0.,) * dim, (1., .2, .1)[:dim], (4, 2, 2)[:dim], cell_type=CELL)
    model = models.create(study=study, mesh=domain, name="tension", units=units.si())
    u = model.field(fields.displacement(domain, degree=DEGREE))
    model.material(constitutive.elasticity.isotropic_elastic(
        young=80.e9, poisson=.25, density=2700.))
    # Symmetry planes leave lateral contraction free.
    for axis in range(dim):
        model.fix(u, on=lambda x, i=axis: np.isclose(x[i], 0.), component=axis)
    end = mesh.boundary(domain, lambda x: np.isclose(x[0], 1.), name="end", tag=5)
    model.traction((1.6e6, 0., 0.)[:dim], on=end)
    step = model.step(target=u, output=run.artifact("fields.xdmf"))
    result = step.solve_result()
    run.publish(result, comm=MPI.COMM_WORLD)


if __name__ == "__main__":
    main()
