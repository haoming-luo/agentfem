# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Minimal standard project for the composite Tet10 explicit formulation.

An integration/teaching fixture, not an application prediction. Consistent SI
units. The formulation is explicitly named; it is not an Abaqus C3D10M alias.
"""

from pathlib import Path
import numpy as np
from mpi4py import MPI
from agentfem import (
    mesh,
    studies,
    models,
    fields,
    constitutive,
    elements,
    loads,
    results,
    units,
    project,
    provenance,
)


def main():
    run = project.current_run(project_root=Path(__file__).parent, comm=MPI.COMM_WORLD)
    domain = mesh.cuboid(
        (0, 0, 0), (1, 1, 1), (1, 1, 1), comm=MPI.COMM_WORLD, cell_type="tetrahedron"
    )
    model = models.create(
        study=studies.dynamic_solid(dimension=3, method="explicit"), mesh=domain, units=units.si()
    )
    u = model.field(
        fields.displacement(
            domain, element_policy=elements.composite_tet10_policy(mean_dilatation=True)
        )
    )
    model.material(constitutive.isotropic_elastic(young=100, poisson=0.25, density=2))
    left = mesh.boundary_region(domain, lambda x: np.isclose(x[0], 0), name="fixed")
    right = mesh.boundary_region(domain, lambda x: np.isclose(x[0], 1), name="loaded")
    model.clamp(u, on=left)
    model.load(loads.traction((1, 0, 0), on=right))
    step = model.step(target=u, dt="auto", steps=5, save_every=1, progress=False)
    result = step.solve_result(
        output=run.output_directory / "fields.xdmf",
        field_variables=("S", "E", "MISES", "SENER"),
        history=results.dynamic_history(
            "station", at=(1, 0.5, 0.5), length_unit="m", time_unit="s"
        ),
    )
    # Composite fields are gathered on rank zero. Publish that one inventory.
    def publish():
        if domain.comm.rank != 0:
            return
        csv, metadata = results.write_dynamic_history(result, run.artifact("history.csv"))
        result.add_artifact("history_csv", csv, required=True)
        result.add_artifact("history_metadata", metadata, required=True)
        run.publish(result)

    provenance.collective_call(publish, comm=domain.comm, label="Composite output")
    return result


if __name__ == "__main__":
    main()
