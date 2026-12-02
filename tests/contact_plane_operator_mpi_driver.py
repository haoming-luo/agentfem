# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Owned-face plane contact assembly against independent force/energy values.

An operator test, not an enabled MPI J2/contact SolutionProcedure.
"""
import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

from agentfem import boundary_models
from agentfem import mesh as mesh_api
from agentfem.boundary_models._petsc_contact_rows import (
    add_contact_coo_tangent, add_contact_nodal_residual,
)
from agentfem.boundary_models.dolfinx_contact_trace import dolfinx_boundary_region_contact_trace
from agentfem.boundary_models.implicit_smooth_contact import linearize_smooth_rigid_contact


def main():
    comm = MPI.COMM_WORLD
    domain = mesh.create_unit_cube(comm, 2, 2, 2)
    space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    displacement = fem.Function(space)
    region = mesh_api.boundary(domain, lambda x: np.isclose(x[0], 1.), name="right")
    adapter = dolfinx_boundary_region_contact_trace(region, space)
    plane = boundary_models.rigid_plane(point=(0.99, 0., 0.), normal=(-1., 0., 0.))
    evaluation = adapter.evaluate(displacement)
    projection = plane.project(evaluation.query_points)
    record = boundary_models.ContactProjectionRecord(adapter.trace.point_ids, projection)
    response = boundary_models.frictionless_penalty_contact_law(500.).evaluate(projection)
    contribution = linearize_smooth_rigid_contact(evaluation, record, response, plane)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    matrix = fem_petsc.assemble_matrix(fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx))
    index_map = space.dofmap.index_map
    blocks = index_map.local_to_global(
        np.arange(index_map.size_local + index_map.num_ghosts, dtype=np.int32))
    scalar_map = (3 * blocks[:, None] + np.arange(3)).ravel()
    residual = displacement.x.petsc_vec.duplicate()
    direction = displacement.x.petsc_vec.duplicate()
    action = displacement.x.petsc_vec.duplicate()
    try:
        add_contact_coo_tangent(matrix, contribution.tangent_rows,
            contribution.tangent_columns, contribution.tangent_values,
            local_to_global=scalar_map)
        matrix.assemble()
        with residual.localForm() as local:
            local.set(0.)
        add_contact_nodal_residual(residual, contribution.nodal_structural_residual,
                                   include_ghosts=True)
        residual.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        resultant = comm.allreduce(residual.array.reshape(-1, 3).sum(axis=0), op=MPI.SUM)
        np.testing.assert_allclose(resultant, [5., 0., 0.], rtol=1e-12, atol=1e-12)
        energy = comm.allreduce(contribution.potential_energy, op=MPI.SUM)
        np.testing.assert_allclose(energy, 0.025, rtol=1e-12, atol=1e-12)
        direction.set(0.)
        direction.array[0::3] = 1.
        matrix.mult(direction, action)
        action_sum = comm.allreduce(action.array.reshape(-1, 3).sum(axis=0), op=MPI.SUM)
        np.testing.assert_allclose(action_sum, [500., 0., 0.], rtol=1e-12, atol=1e-12)
        if comm.rank == 0:
            print(f"plane operator: {comm.size} ranks; force=5, energy=0.025, tangent=500", flush=True)
    finally:
        for item in (matrix, residual, direction, action):
            item.destroy()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
