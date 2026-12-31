# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Degree-of-freedom location and vector ownership helpers."""

from __future__ import annotations

from dolfinx import fem


def _tagged_location(location):
    selection = getattr(location, "selection", None)
    if selection not in {"tagged", "hybrid"}:
        return None
    domain = location.domain
    return domain.topology.dim - 1, location.facets


def locate_dofs(V, marker):
    """Locate dofs from a geometric marker or a tagged boundary region."""

    tagged = _tagged_location(marker)
    if tagged is not None:
        entity_dim, entities = tagged
        return fem.locate_dofs_topological(V, entity_dim, entities)
    if V.component():
        return locate_paired_dofs(V, V.collapse()[0], marker)[0]
    geometric_marker = getattr(marker, "marker", marker)
    return fem.locate_dofs_geometrical(V, geometric_marker)


def locate_component_dofs(V, component: int, marker):
    """Locate parent dofs for one vector component on a marker or region."""

    tagged = _tagged_location(marker)
    if tagged is not None:
        entity_dim, entities = tagged
        return fem.locate_dofs_topological(V.sub(component), entity_dim, entities)
    geometric_marker = getattr(marker, "marker", marker)
    Vc, _ = V.sub(component).collapse()
    parent_dofs, _ = fem.locate_dofs_geometrical(
        (V.sub(component), Vc), geometric_marker
    )
    return parent_dofs


def locate_paired_dofs(space,collapsed,location):
    """Find matching boundary DOFs in a subspace and its standalone copy."""
    spaces = (space,collapsed)
    tagged = _tagged_location(location)
    if tagged is not None:
        return fem.locate_dofs_topological(spaces,*tagged)
    return fem.locate_dofs_geometrical(spaces,getattr(location,"marker",location))


def owned_dirichlet_dofs(bcs, *, dtype=None):
    """Unique owned scalar indices, sorted in the local layout of one space.

    Input BCs may refer to different components of that same space. Never
    sum a shared corner twice or include another rank's ghost entries.
    """
    import numpy as np

    selected = []
    for bc in bcs:
        ids, stop = bc.dof_indices()
        selected.append(np.asarray(ids[:stop]))
    if not selected:
        return np.empty(0, dtype=np.int32 if dtype is None else dtype)
    flat = selected[0] if len(selected) == 1 else np.concatenate(selected)
    unique = np.unique(flat)
    return unique if dtype is None else unique.astype(dtype, copy=False)


def owned_size(function: fem.Function) -> int:
    """Number of owned scalar entries in a DOLFINx function vector."""

    function = _unwrap(function)
    dofmap = function.function_space.dofmap
    return dofmap.index_map.size_local * dofmap.index_map_bs


def owned_array(function: fem.Function):
    """Writable owned slice of a DOLFINx function vector."""

    function = _unwrap(function)
    return function.x.array[: owned_size(function)]


def assign_owned(function: fem.Function, values) -> None:
    """Assign owned entries and update ghost entries."""

    function = _unwrap(function)
    owned_array(function)[:] = values
    function.x.scatter_forward()


def copy_function(target: fem.Function, source: fem.Function) -> None:
    """Copy one finite-element function into another and update ghosts."""

    target = _unwrap(target)
    source = _unwrap(source)
    target.x.array[:] = source.x.array
    target.x.scatter_forward()


def _unwrap(function):
    return function.function if hasattr(function, "function") and hasattr(function, "x") else function
