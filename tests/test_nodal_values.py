# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Point-value snapshots on ordinary, high-order and mixed shell spaces."""

import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI

from agentfem import dynamics, elements, fields, mesh, results


def test_owned_scalar_nodes_have_no_ghost_duplicates_and_keep_dof_order():
    domain = mesh.rectangle((0.0, 0.0), (2.0, 1.0), (4, 3), cell_type="triangle")
    u = fields.scalar_unknown(domain, degree=2)
    u.value.interpolate(lambda x: x[0] ** 2 - 3 * x[1])
    x, y = results.nodal_values(u)
    assert domain.comm.allreduce(len(x)) == 9 * 7
    assert x.shape == (len(y), 2) and y.shape[1] == 1
    np.testing.assert_array_equal(y[:, 0], u.value.x.array[: len(y)])
    np.testing.assert_allclose(y[:, 0], x[:, 0] ** 2 - 3 * x[:, 1], atol=1.0e-13)
    y[:] = 42.0
    np.testing.assert_allclose(
        results.nodal_values(u.value)[1][:, 0], x[:, 0] ** 2 - 3 * x[:, 1], atol=1.0e-13
    )


def test_custom_nodal_vector_and_rejected_layouts():
    d = mesh.rectangle(
        (0.0, 0.0), (2.0, 1.0), (1, 1), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    u = fields.displacement(d, element=elements.quad8_displacement_element())
    u.value.interpolate(lambda x: np.vstack((x[0] + x[1], x[0] - x[1])))
    x, y = results.nodal_values(fields.Field(u.value))
    assert x.shape == y.shape == (8, 2)
    np.testing.assert_allclose(
        y, np.column_stack((x.sum(axis=1), x[:, 0] - x[:, 1])), atol=1.0e-13
    )
    for element in [("DG", 0), ("Lagrange", 1, (2, 2)), ("RT", 1)]:
        with pytest.raises(ValueError, match="nodal"):
            results.nodal_values(fem.Function(fem.functionspace(d, element)))
    with pytest.raises(TypeError, match="live"):
        results.nodal_values(y)


def test_mixed_pressure_uses_its_own_nodes_and_not_the_displacement_grid():
    domain = mesh.rectangle((0.0, 0.0), (1.0, 1.0), (3, 2), cell_type="triangle")
    pair = fields.displacement_pressure(
        domain, displacement_degree=2, pressure_degree=1, pressure_family="CG"
    )
    pair.pressure.value.interpolate(lambda x: 4 * x[0] - x[1])
    x, pressure = results.nodal_values(results.FieldResult("P", pair.pressure))
    assert domain.comm.allreduce(len(x)) == 4 * 3
    np.testing.assert_allclose(pressure[:, 0], 4 * x[:, 0] - x[:, 1], atol=1.0e-14)
    with pytest.raises(ValueError, match="nodes"):
        results.nodal_values(results.FieldResult("P", pair.pressure, location="cells"))
    with pytest.raises(TypeError, match="live"):
        results.nodal_values(results.FieldResult("P", artifact="offline.h5"))


def test_shell_modes_keep_parent_components_distinct():
    domain = mesh.mapped_grid(
        axes=([0.0, 1.0, 2.0], [0.0, 1.0]),
        mapping=lambda x: np.vstack((x, 0 * x[0])),
        cell_type="quadrilateral",
        comm=MPI.COMM_SELF,
    )
    shell = fields.shell(domain)
    with pytest.raises(ValueError, match="nodal"):
        results.nodal_values(shell)
    shell.displacement.interpolate(lambda x: x + 2.0)
    shell.rotation.interpolate(lambda x: -x - 5.0)
    column = shell.value.x.array.copy()
    basis = dynamics.ModalBasis(np.array([1.0, 2.0]), np.column_stack((column, -3 * column)))
    for field, offset, sign in [(shell.displacement, 2.0, 1.0), (shell.rotation, 5.0, -1.0)]:
        x, y = results.nodal_values(field)
        np.testing.assert_allclose(y, sign * (x + offset))
        points, modes = basis.nodal_values(field)
        np.testing.assert_array_equal(points, x)
        np.testing.assert_allclose(modes, np.stack((y, -3 * y), axis=2))
        modes[:] = 0.0
        np.testing.assert_array_equal(basis.modes[:, 0], column)
    with pytest.raises(ValueError, match="parent"):
        basis.nodal_values(shell.rotation.collapse())
