# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility selector for projects that named a boundary instead of a support."""

import numpy as np
from mpi4py import MPI

from ..kernel import dofs
from .plan import _HeatReactionHistory


class _BoundaryReaction(_HeatReactionHistory):
    def _support(self, step):
        space = step.current.function_space
        same_mesh = getattr(self.bc, "domain", None) is space.mesh
        if not space.mesh.comm.allreduce(same_mesh, op=MPI.LAND):
            raise ValueError("Select a prescribed-temperature boundary on this mesh.")
        rows = np.asarray(dofs.locate_dofs(space, self.bc))
        selected = np.unique(rows[rows < space.dofmap.index_map.size_local])
        matches = []
        for support in step.problem.bcs:
            ids, owned = support.dof_indices()
            same = np.array_equal(selected, np.sort(ids[:owned]))
            if space.mesh.comm.allreduce(same, op=MPI.LAND):
                matches.append(support)
        if len(matches) != 1:
            raise ValueError("Select one unambiguous prescribed-temperature boundary.")
        return matches[0]


def heat_reaction_history(name, *, on, unit=None):
    """Match a whole boundary to one active support. Prefer results.heat_reaction_history."""
    return _BoundaryReaction(name, on, unit)
