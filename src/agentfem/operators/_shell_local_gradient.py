# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Remove a cellwise rigid translation before differentiating nodal values."""

import numpy as np
from basix.ufl import element
from dolfinx import fem


def compensated_add(base, increment):
    """Error-free TwoSum split of an addition of two finite binary64 arrays."""
    total = base + increment
    taken = total - base
    return total, (base - (total - taken)) + (increment - taken)


class LocalTranslation:
    """P2 field with exactly the same cell gradients, not a physical position."""

    def __init__(self, state):
        continuous, parent = state.function_space.sub(0).collapse()
        mesh = continuous.mesh
        dg = fem.functionspace(mesh, element("DG", mesh.basix_cell(), 2, shape=(3,)))
        self.field = fem.Function(dg)
        self.state = state
        self.tail = fem.Function(state.function_space)
        self.accepted_tail = fem.Function(state.function_space)
        # Our affine triangular P2 has a single midpoint per edge: local
        # orientation cannot permute any of its entity-interior values.
        np.testing.assert_allclose(
            continuous.element.interpolation_points,
            dg.element.interpolation_points,
            atol=1e-14,
            rtol=0,
        )
        nc = mesh.topology.index_map(2).size_local
        src = np.array(
            [continuous.dofmap.cell_dofs(i) for i in range(nc)], dtype=int
        ).reshape(nc, 6)
        self.dst = np.array(
            [dg.dofmap.cell_dofs(i) for i in range(nc)], dtype=int
        ).reshape(nc, 6)
        if continuous.dofmap.bs != 3 or dg.dofmap.bs != 3:
            raise ValueError("Expected blocked vector P2 displacement.")
        self.src = np.asarray(parent).ravel()[3 * src[..., None] + np.arange(3)]
        self.translation = np.zeros(state.x.array.shape, dtype=bool)
        self.translation[self.src.ravel()] = True

    def update(self):
        values = self.state.x.array[self.src]
        tail = self.tail.x.array[self.src]
        self.field.x.array.reshape(-1, 3)[self.dst] = (values - values[:, :1]) + (
            tail - tail[:, :1]
        )
        self.field.x.scatter_forward()
