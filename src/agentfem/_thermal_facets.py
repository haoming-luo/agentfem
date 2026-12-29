# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Lower independently tagged thermal boundaries to one exterior measure."""

from dataclasses import replace

import numpy as np

from . import loads, mesh
from .boundary_models.thermal import ConvectionBoundary


def _on_region(item, region):
    if isinstance(item, loads.AmplitudeLoad):
        return replace(item, load=_on_region(item.load, region))
    if isinstance(item, loads.BoundaryLoad):
        return replace(item, location=region, measure=region.measure)
    return replace(item, location=region)


def thermal_terms(model, *, include_loads):
    """Preserve additive overlaps and live constants without editing the Model.

    DOLFINx requires one MeshTags object for all ds terms in a form. Group
    facets by the *set of terms* that own them, including across MPI ranks.
    Only membership patterns cross ranks, never facet indices. Every rank
    builds the same form even if it owns no facets from a particular group.
    """
    boundaries = tuple(model.boundary_models)
    sources = tuple(model.loads) if include_loads else ()
    terms = boundaries + sources
    selected = {}
    for index, term in enumerate(terms):
        raw = term.load if isinstance(term, loads.AmplitudeLoad) else term
        if not isinstance(raw, (ConvectionBoundary, loads.BoundaryLoad)):
            continue
        region = raw.location
        if isinstance(region, mesh.BoundaryRegion) and region.facet_tags is not None:
            if region.domain is not model.mesh:
                raise ValueError("Thermal boundary and Model must use the same mesh.")
            selected[index] = region
    if len({id(v.facet_tags) for v in selected.values()}) < 2:
        return boundaries, sources

    from dolfinx.mesh import meshtags

    owners = {}
    for index, region in selected.items():
        for facet in region.facets:
            owners.setdefault(int(facet), []).append(index)
    facets = np.array(sorted(owners), dtype=np.int32)
    patterns = [tuple(owners[f]) for f in facets]
    groups = model.mesh.comm.allgather(set(patterns))
    # Include empty selectors in the form so a boundary never disappears
    # just because its selection has no facets.
    present = set().union(*groups)
    covered = {index for group in present for index in group}
    labels = sorted(present | {(i,) for i in selected if i not in covered})
    ids = {group: i for i, group in enumerate(labels, start=1)}
    values = np.array([ids[group] for group in patterns], dtype=np.int32)
    tags = meshtags(model.mesh, model.mesh.topology.dim - 1, facets, values)
    ds = mesh.boundary_measure(model.mesh, tags)

    def expand(index):
        if index not in selected:
            yield terms[index]
            return
        for group, tag in ids.items():
            if index in group:
                region = replace(selected[index], tag=tag, facet_tags=tags, ds=ds)
                yield _on_region(terms[index], region)

    return (
        tuple(t for i in range(len(boundaries)) for t in expand(i)),
        tuple(t for i in range(len(boundaries), len(terms)) for t in expand(i)),
    )
