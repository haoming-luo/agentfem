# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Contact-row assembly discriminator; does not admit a distributed solver."""
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from agentfem.boundary_models._petsc_contact_rows import (
    add_contact_coo_tangent, add_contact_nodal_residual,
)


def main():
    comm = MPI.COMM_WORLD
    n = 2 * comm.size
    matrix = PETSc.Mat().createAIJ((n, n), nnz=n, comm=comm)
    matrix.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    start, end = matrix.getOwnershipRange()
    for i in range(start, end):
        matrix.setValue(i, i, 3.)
    matrix.assemble()
    # Both active ranks contribute to the same global rows through different
    # local identities. Additional ranks deliberately own no contact facets.
    mapping = np.array([n - 1, 0, 1], dtype=np.int64)
    if comm.rank < 2:
        rows = np.array([0, 0, 1, 2], dtype=np.int64)
        cols = np.array([1, 1, 0, 2], dtype=np.int64)
        values = np.array([2., -1., 4., 9.]) * (comm.rank + 1)
    else:
        rows = cols = np.empty(0, dtype=np.int64)
        values = np.empty(0)
    try:
        # One bad rank must fail on every rank before touching the matrix.
        bad = values.copy()
        if comm.rank == 0:
            bad[0] = np.nan
        state = matrix.stateGet()
        try:
            add_contact_coo_tangent(matrix, rows, cols, bad,
                                    constrained_dofs=(2,), local_to_global=mapping)
        except ValueError as exc:
            assert "rank 0" in str(exc)
        else:
            raise AssertionError("Invalid rank must reject collectively")
        assert matrix.stateGet() == state
        add_contact_coo_tangent(matrix, rows, cols, values,
                                constrained_dofs=(2,), local_to_global=mapping)
        matrix.assemble()
        expected = 3. * np.eye(n)
        weight = sum(range(1, min(comm.size, 2) + 1))
        expected[n - 1, 0] += weight
        expected[0, n - 1] += 4. * weight
        owned_rows = np.arange(start, end, dtype=PETSc.IntType)
        columns = np.arange(n, dtype=PETSc.IntType)
        np.testing.assert_array_equal(matrix.getValues(owned_rows, columns),
                                      expected[start:end])
        next_rank = (comm.rank + 1) % comm.size
        ghosts = np.arange(3 * next_rank, 3 * next_rank + 3, dtype=PETSc.IntType)
        vector = PETSc.Vec().createGhost(ghosts, size=(3, 3 * comm.size), comm=comm)
        try:
            with vector.localForm() as local:
                local.set(0.)
            residual = np.array([[comm.rank + 1.] * 3, [10. * (comm.rank + 1)] * 3])
            add_contact_nodal_residual(vector, residual, include_ghosts=True)
            vector.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                               mode=PETSc.ScatterMode.REVERSE)
            previous_rank = (comm.rank - 1) % comm.size
            np.testing.assert_array_equal(vector.array,
                np.full(3, comm.rank + 1. + 10. * (previous_rank + 1)))
        finally:
            vector.destroy()
        if comm.rank == 0:
            print(f"contact rows: {comm.size} ranks passed", flush=True)
    finally:
        matrix.destroy()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
