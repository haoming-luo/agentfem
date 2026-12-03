"""Scordelis--Lo elastic roof through Model -> Step -> standard Result.

python examples/elastic_shell_roof.py --cells 16 --output outputs/shell-roof
mpiexec -n 2 python examples/elastic_shell_roof.py --output outputs/shell-roof-mpi
"""

import argparse
from pathlib import Path

import numpy as np
import ufl
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh as dm
from mpi4py import MPI

from agentfem import fields, mesh, models, operators, solvers, studies


def run(*, cells=16, output=Path("outputs/shell-roof"), comm=MPI.COMM_WORLD):
    if cells < 2:
        raise ValueError("Use at least two cells per direction.")
    a, b = np.meshgrid(np.linspace(0, 1, cells+1), np.linspace(0, 1, cells+1), indexing="ij")
    angle = np.deg2rad(40)*b.ravel()
    xyz = np.column_stack((25*a.ravel(), 25*np.sin(angle), 25*np.cos(angle)))
    triangles = []
    for i in range(cells):
        for j in range(cells):
            p = i*(cells+1)+j
            triangles.extend(((p, p+cells+1, p+1), (p+1, p+cells+1, p+cells+2)))
    topology = np.asarray(triangles, dtype=np.int64)
    if comm.rank != 0:
        topology, xyz = np.empty((0, 3), dtype=np.int64), np.empty((0, 3))
    domain = mesh.from_arrays(cells=topology, coordinates=xyz, comm=comm,
        coordinate_element=ufl.Mesh(element("P", "triangle", 1, shape=(3,))))
    study = studies.linear_static(physics="solid_mechanics", dimension=3, assumption="shell")
    model = models.create(study=study, mesh=domain, name="Scordelis-Lo roof")
    W = fem.functionspace(domain, mixed_element([
        element("P", "triangle", 2, shape=(3,)), element("CR", "triangle", 1, shape=(3,))]))
    target = model.field(fields.UnknownField("shell", W, fem.Function(W),
                                             ufl.TrialFunction(W), ufl.TestFunction(W)))
    stiffness = operators.linear_shell_operator(target.trial, target.test,
        young=4.32e8, poisson=0., thickness=.25)
    load = operators.from_ufl(-90*ufl.split(target.test)[0][2]*ufl.dx, name="roof_weight")
    constrained = []
    # Axial rotations transform differently from polar displacements under
    # reflection. The end diaphragm leaves longitudinal displacement free.
    for selector, components in (
        (lambda x: np.isclose(x[0], 0), ((0, 0), (1, 1), (1, 2))),
        (lambda x: np.isclose(x[1], 0), ((0, 1), (1, 0), (1, 2))),
        (lambda x: np.isclose(x[0], 25), ((0, 1), (0, 2))),
    ):
        facets = dm.locate_entities_boundary(domain, 1, selector)
        for field, axis in components:
            constrained.extend(fem.locate_dofs_topological(W.sub(field).sub(axis), 1, facets))
    bc = fem.dirichletbc(fem.Function(W), np.unique(constrained).astype(np.int32))
    step = model.step(target=target, K=stiffness, F=load, constraints=[bc],
        solver_options=solvers.LinearSolverOptions(factor_solver_type="mumps"),
        output=Path(output)/"results.xdmf")
    result = step.solve_result(strict_output=True)
    result.write_manifest(Path(output)/"result.json", comm=comm)
    if comm.rank == 0:
        print(f"Completed: {Path(output)/'results.xdmf'}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("outputs/shell-roof"))
    args = parser.parse_args()
    run(cells=args.cells, output=args.output)
