# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Absolute prescribed-displacement updates shared by incremental solvers."""

import numpy as np
from dolfinx import default_scalar_type
from mpi4py import MPI

from .._mpi_collectives import object_allreduce


def scale_prescribed_values(prescribed_values, factor: float) -> None:
    """Rebuild each value from its target so a cutback never compounds the last trial."""

    for constant, target, _boundary_condition in prescribed_values:
        prescribed = factor * target
        # Respect the native scalar type even before the first assigned value.
        dtype = np.asarray(getattr(constant, "value", default_scalar_type(0))).dtype
        constant.value = (
            dtype.type(prescribed.item())
            if prescribed.ndim == 0 or prescribed.size == 1
            else np.asarray(prescribed, dtype=dtype)
        )


def active_targets(prescribed_values, comm):
    """None means no motion globally; a rank with no local targets still participates."""
    active = [(target, bc) for _, target, bc in prescribed_values if np.any(target)]
    moving = bool(active)
    if comm.size > 1 and any(target.ndim for _, target, _ in prescribed_values):
        moving = object_allreduce(comm, moving, op=MPI.LOR)
    return active if moving else None


def generalized_reaction(active, reaction, comm):
    """Reaction conjugate to unit amplitude, pairing nodal targets in BC order."""
    local = 0.0
    for target, bc in active:
        dofs, owned = bc.dof_indices()
        forces = reaction[dofs[:owned]]
        if target.ndim == 0:
            local += float(np.sum(forces)) * float(target)
        else:
            local += float(forces @ target[:owned])
    return float(object_allreduce(comm, local, op=MPI.SUM))


__all__ = ()
