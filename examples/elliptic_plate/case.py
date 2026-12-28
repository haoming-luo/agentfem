# SPDX-License-Identifier: Apache-2.0
"""Bend a thick quarter-elliptical plate with a uniform top pressure (SI)."""
import numpy as np
from mpi4py import MPI

from agentfem import fields, mesh, models, project, results, studies, units
from agentfem.constitutive import elasticity


def simulate(output=None, *, pressure=1.e6, comm=MPI.COMM_WORLD):
    inner, outer = (2., 1.), (3.25, 2.75)    # ellipse semiaxes, m
    thickness = .6                            # top at z=thickness
    nr, na, nz = 4, 12, 2                     # quadratic hexahedra

    def quarter_plate(p):
        radial, theta, z = p
        a, b = [lo + radial*(hi-lo) for lo, hi in zip(inner, outer)]
        return np.array([a*np.cos(theta), b*np.sin(theta), z])

    domain = mesh.mapped_grid(axes=(np.linspace(0., 1., 2*nr+1),
        np.linspace(np.pi/2, 0., 2*na+1), np.linspace(0., thickness, 2*nz+1)),
        mapping=quarter_plate, cell_type="hexahedron", geometry_degree=2, comm=comm)
    study = studies.static_solid(dimension=3)
    model = models.create(study=study, mesh=domain, units=units.si(), name="Thick elliptical plate")
    u = model.field(fields.displacement(domain, degree=2))
    steel = elasticity.isotropic_elastic(young=210.e9, poisson=.3, density=7800.)
    model.material(steel)

    # Symmetry on the cut planes. Restrain radial-plane motion at the rim;
    # only its mid-thickness line is held vertically, not the entire rim.
    def on_rim(x):
        return np.isclose((x[0]/outer[0])**2 + (x[1]/outer[1])**2, 1., rtol=0., atol=2.e-8)

    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1), component="x")
    model.fix(u, on=mesh.face(domain, axis="y", value=0., tag=2), component="y")
    model.fix(u, on=mesh.boundary_region(domain, on_rim, name="outer rim", tag=3), components=("x", "y"))
    model.fix(u, on=lambda x: on_rim(x) & np.isclose(x[2], thickness/2), component="z")
    model.traction((0., 0., -pressure), on=mesh.face(domain, axis="z", value=thickness, tag=4))
    result = model.step(target=u).solve_result(output=output, strict_output=output is not None)

    # The surface probe is a recovered stress, distinct from the raw cell field S.
    point = (inner[0], 0., thickness)
    syy = results.project(elasticity.stress(u.value, steel, study=study)[1, 1],
                          domain=domain, family="Lagrange", degree=1, name="S22_recovered")
    result.add_quantity("surface_S22_D", float(results.probe(syy, at=point)), unit="Pa",
                        description="Continuous P1 L2 recovery on the top surface at the inner x-axis tip")
    result.add_quantity("displacement_D", results.probe(u.value, at=point), unit="m")
    return result


def main():
    run = project.current_run(comm=MPI.COMM_WORLD)
    result = simulate(output=run.artifact("results.xdmf"))
    run.publish(result, comm=MPI.COMM_WORLD)
    return result


if __name__ == "__main__":
    main()
