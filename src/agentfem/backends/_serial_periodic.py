# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact one-rank matching-face constraints for real nodal spaces."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ._compiled_forms import UnsupportedForm


def _unique_match(source, destination, tolerance):
    """Use the same absolute tolerance in each coordinate; never snap."""
    if not len(source) or not len(destination):
        raise ValueError("Missing opposite periodic face.")
    matches = cKDTree(destination).query_ball_point(source, tolerance, p=np.inf)
    if any(len(indices) != 1 for indices in matches):
        raise ValueError("Periodic positions require exactly one matching opposite node.")
    return np.asarray([indices[0] for indices in matches])


def paired_nodes(x, lower, upper, axes, tolerance):
    """Check each pair of faces before mapping corners straight to roots."""
    on_max = np.zeros(len(x), dtype=bool)
    target = x.copy()
    for axis in axes:
        lo = np.flatnonzero(np.abs(x[:, axis] - lower[axis]) <= tolerance)
        hi = np.flatnonzero(np.abs(x[:, axis] - upper[axis]) <= tolerance)
        if len(lo) != len(hi) or np.intersect1d(lo, hi).size:
            raise ValueError("Periodic faces must be disjoint with matching node counts.")
        shifted = x[hi].copy()
        shifted[:, axis] -= upper[axis] - lower[axis]
        if np.unique(_unique_match(shifted, x[lo], tolerance)).size != len(lo):
            raise ValueError("Periodic face pairing is not one-to-one.")
        on_max[hi] = True
        target[hi, axis] = shifted[:, axis]
    slaves = np.flatnonzero(on_max)
    roots = np.flatnonzero(~on_max)
    return slaves, roots[_unique_match(target[slaves], x[roots], tolerance)]


class SerialPeriodic:
    """One unit master per slave. Reuse MPC graph diagnostics and dual recovery."""

    serial_only = True

    def __init__(self, space, lower, upper, axes, tolerance):
        from dolfinx.graph import adjacencylist

        dm = space.dofmap
        bs = dm.index_map_bs
        el = space.element.basix_element
        if (space.mesh.comm.size != 1 or dm.bs != bs or el.family.name != "P"
                or el.discontinuous or not el.interpolation_is_identity):
            raise UnsupportedForm("Periodic elimination requires one rank and continuous nodal Lagrange dofs.")
        self.function_space = space
        x = space.tabulate_dof_coordinates()[:, :len(lower)]
        slave, master = paired_nodes(x, lower, upper, axes, tolerance)
        component = np.arange(bs)
        self.slaves = (bs * slave[:, None] + component).ravel().astype(np.int32)
        self.roots = (bs * master[:, None] + component).ravel().astype(np.int32)
        self.num_local_slaves = len(self.slaves)
        n = dm.index_map.size_local * bs
        self.offsets = np.zeros(n + 1, dtype=np.int32)
        self.offsets[self.slaves + 1] = 1
        np.cumsum(self.offsets, out=self.offsets)
        self.masters = adjacencylist(self.roots, self.offsets)

    def coefficients(self):
        return np.ones(self.num_local_slaves), self.offsets

    def reduction(self, fixed):
        """Return T mapping free independent values; Dirichlet lift is separate."""
        if np.any(fixed[self.slaves]):
            raise ValueError("Dirichlet and MPC slave DOFs overlap.")
        free = ~fixed
        free[self.slaves] = False
        column = np.full(free.size, -1)
        column[free] = np.arange(free.sum())
        column[self.slaves] = column[self.roots]
        rows = np.flatnonzero(column >= 0)
        return csr_matrix((np.ones(rows.size), (rows, column[rows])),
                          shape=(free.size, int(free.sum())))
