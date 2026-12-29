"""Elastic cantilever under an end couple. Lengths in mm, forces in N."""

from pathlib import Path

import numpy as np
from agentfem import fields, loads, mesh, models, operators, project, studies, units


def main():
    length, width, thickness = 100., 20., 2.
    young, poisson = 200_000., 0.  # MPa; zero Poisson ratio gives pure cylindrical bending
    moment = 20.  # N mm per mm of free edge, about +Y

    panel = mesh.mapped_grid(
        axes=(np.linspace(0, length, 21), np.linspace(0, width, 5)),
        mapping=lambda xy: np.vstack((xy, np.zeros_like(xy[0]))),
        cell_type="quadrilateral",
    )
    edges = mesh.partition_boundaries(panel, root=lambda x: np.isclose(x[0], 0.),
                                      tip=lambda x: np.isclose(x[0], length))
    system = units.consistent(length="mm", force="N", time="s")
    model = models.create(study=studies.static_solid(dimension=3, assumption="shell"),
                          mesh=panel, units=system)
    shell = model.field(fields.shell(panel))
    stiffness = operators.linear_shell_operator(
        shell.trial, shell.test, young=young, poisson=poisson, thickness=thickness)
    model.clamp(shell, on=edges["root"])
    couple = loads.shell_edge_moment((0., moment, 0.), on=edges["tip"])
    model.load(couple)

    step = model.step(target=shell, K=stiffness)
    run = project.current_run(project_root=Path(__file__).resolve().parent, comm=panel.comm)
    result = step.solve_result(output=run.artifact("results.xdmf"), strict_output=True,
                               field_variables=("SF", "SM", "SQ", "S_SP1", "S_SP2", "S_SP3"))
    # For nu=0 the section rigidity per unit width is E*t^3/12.
    curvature = 12*moment/(young*thickness**3)
    reference = .5*moment*width*curvature*length
    result.add_scientific_inputs(case=Path(__file__), section=stiffness.metadata,
                                 load=couple, clamp=edges["root"].name,
                                 length_mm=length, width_mm=width)
    result.add_quantity("reference_energy", reference, unit=system.energy)
    result.add_quantity("relative_energy_error", abs(result.quantity("strain_energy")/reference-1.))
    run.publish(result, comm=panel.comm)
    return result


if __name__ == "__main__":
    main()
