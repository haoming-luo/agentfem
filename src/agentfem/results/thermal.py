# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Thermal diagnostics on accepted increments."""

from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

from ..kernel import dofs
from .plan import HistoryRequest
from .quantities import reaction_resultant


class _HeatReactionRequest(HistoryRequest):
    needs_increment_reaction = True


def heat_reaction_history(name, *, on, unit=None):
    """Net inward rate at a prescribed-temperature boundary (zero at t=0).

    Sum the full implicit Euler residual C ΔT/dt + K T − Q on the chosen
    rows, including transient storage and natural boundary terms. Use
    disjoint Dirichlet nodes for distinct reactions; a shared corner would
    count in each sum. No weak, multiplier or contact reactions.
    """
    def evaluate(step, t):
        if (not getattr(getattr(step, "study", None), "is_heat_transfer", False)
                or step.study.analysis != "first_order_transient"
                or step.current.ufl_shape or getattr(on, "domain", None) is not step.current.function_space.mesh):
            raise ValueError("Expected scalar transient heat and a boundary on the same mesh.")
        problem = getattr(step.problem, "problem", step.problem)
        if getattr(problem, "mpc_constraint", None) is not None:
            raise ValueError("Thermal reactions require strong constraints without MPC.")
        if t == 0.:
            space = step.current.function_space
            indices = np.asarray(dofs.locate_dofs(space, on))
            owned = indices[indices < space.dofmap.index_map.size_local]
            fixed = set()
            for bc in problem.bcs:
                rows, count = bc.dof_indices()
                fixed.update(rows[:count])
            comm = space.mesh.comm
            if not comm.allreduce(owned.size) or comm.allreduce(bool(set(owned)-fixed), op=MPI.LOR):
                raise ValueError("Select a nonempty prescribed-temperature boundary for thermal reactions.")
            return 0.
        return reaction_resultant(SimpleNamespace(
            reaction_field=lambda name: step._increment_reaction), on=on)

    return _HeatReactionRequest(name, evaluate, unit=unit,
                                description="Inward prescribed-temperature reaction; initial value zero.")
