# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Standard boundary-condition construction and application."""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import default_scalar_type

from mpi4py import MPI

from .._mpi_collectives import object_allgather, object_allreduce
from ..kernel import dofs


def scalar_constant(domain, value=0.0):
    """Create a scalar DOLFINx constant."""

    return fem.Constant(domain, default_scalar_type(value))


class _ProfileValues:
    """Mutable Dirichlet values in BC order for the existing amplitude/rollback path."""

    def __init__(self, field, indices):
        self.field, self.indices = field, indices

    @property
    def value(self):
        return self.field.x.array[self.indices]

    @value.setter
    def value(self, values):
        self.field.x.array[self.indices] = values
        self.field.x.scatter_forward()


def component_profile(space, component, location, profile):
    """Restrict a scalar spatial profile to one component, leaving the others free."""
    domain = space.mesh
    if getattr(location, "domain", domain) is not domain:
        raise ValueError("Select a profile region on the target mesh.")
    sub = space.sub(component)
    scalar, _ = sub.collapse()
    if scalar.ufl_element().sobolev_space != ufl.H1 or not scalar.element.interpolation_ident:
        raise ValueError("A spatial profile requires a continuous nodal component.")
    pair = dofs.locate_paired_dofs(sub, scalar, location)
    field = fem.Function(scalar)
    bc = fem.dirichletbc(field, pair, sub)
    parent, owned = bc.dof_indices()
    if not object_allreduce(domain.comm, int(owned), op=MPI.SUM):
        raise ValueError("The profile region selected no nodes.")
    # DOLFINx orders constrained parent DOFs by ownership; keep the matching
    # scalar indices for the same order, including copies on ghost ranks.
    order = np.argsort(pair[0])
    indices = pair[1][order]
    data = _ProfileValues(field, indices)
    error = None
    try:
        if not np.array_equal(parent, pair[0][order]):
            raise ValueError("Inconsistent parent and component node maps.")
        if owned:
            points = scalar.tabulate_dof_coordinates()[indices[:owned], : domain.geometry.dim]
            values = np.asarray(profile(points.T))
            if (
                values.shape != (owned,)
                or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()
            ):
                raise ValueError("Return one finite real value per selected node.")
            with np.errstate(over="raise"):
                field.x.array[indices[:owned]] = values
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    errors = object_allgather(domain.comm, error)
    if any(errors):
        raise ValueError("Invalid spatial profile: " + "; ".join(filter(None, errors)))
    field.x.scatter_forward()
    return data, bc


def component_dirichlet_bc(V, component: int, marker=None, value=0.0, *, location=None):
    """Create a Dirichlet BC for one component of a vector function space.

    Returns ``(constant, bc)`` so callers can update ``constant.value`` during
    transient solves.
    """

    marker = _marker(marker, location)
    space = _space(V)
    constant = scalar_constant(space.mesh, value)
    component_dofs = dofs.locate_component_dofs(space, component, marker)
    bc = fem.dirichletbc(constant, component_dofs, space.sub(component))
    return constant, bc


def scalar_dirichlet_bc(V, marker=None, value=0.0, *, location=None):
    """Create a Dirichlet BC for a scalar function space.

    Returns ``(constant, bc)`` so callers can update ``constant.value`` during
    transient solves.
    """

    marker = _marker(marker, location)
    space = _space(V)
    constant = scalar_constant(space.mesh, value)
    scalar_dofs = dofs.locate_dofs(space, marker)
    bc = fem.dirichletbc(constant, scalar_dofs, space)
    return constant, bc


def apply_dirichlet_bcs(function, bcs) -> None:
    """Apply strong Dirichlet boundary conditions to a function vector."""

    for bc in bcs:
        bc.set(function.x.array)
    function.x.scatter_forward()


def _space(V):
    if hasattr(V, "function_space"):
        return V.function_space
    return V.space if hasattr(V, "space") else V


def _marker(marker, location):
    selected = location if location is not None else marker
    if selected is None:
        raise ValueError("A marker or location is required for a Dirichlet boundary.")
    # Preserve BoundaryRegion selection semantics so imported physical tags can
    # drive both strong constraints and weak loads.
    if hasattr(selected, "selection"):
        return selected
    return selected.marker if hasattr(selected, "marker") else selected
