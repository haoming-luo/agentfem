# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Collective point location and evaluation. No geometry survives a call."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from dolfinx import geometry as geometry_api
from mpi4py import MPI

from .. import _mpi_collectives, fields as field_api
from .._observations import _require_unmasked
from ..provenance import collective_call


@dataclass(frozen=True)
class PointSample:
    """Point values with distinct mesh coverage and numerical validity masks."""
    coordinates: np.ndarray
    values: np.ndarray
    located: np.ndarray
    finite: np.ndarray

    def summary(self):
        count = len(self.located)
        valid = self.located & self.finite
        return {"point_count": count, "located_count": int(np.sum(self.located)),
                "finite_count": int(np.sum(valid)),
                "mesh_coverage": float(np.mean(self.located)) if count else None,
                "valid_coverage": float(np.mean(valid)) if count else None,
                "missing_indices": np.flatnonzero(~self.located).tolist(),
                "nonfinite_inside_indices": np.flatnonzero(self.located & ~self.finite).tolist()}


def _single_point(point, domain) -> np.ndarray:
    _require_unmasked(point, label="point coordinates")
    selected = np.asarray(point, dtype=domain.geometry.x.dtype)
    if selected.ndim != 1:
        raise ValueError("A probe point must be one coordinate vector.")
    return _point_array(selected.reshape(1, -1), domain)


def _point_array(points, domain) -> np.ndarray:
    _require_unmasked(points, label="point coordinates")
    selected = np.asarray(points, dtype=domain.geometry.x.dtype)
    if selected.ndim == 1 and domain.geometry.dim == 1:
        selected = selected.reshape(-1, 1)
    if selected.ndim != 2:
        raise ValueError("Point coordinates must have shape (number, dimension).")
    if not np.all(np.isfinite(selected)):
        raise ValueError("Point coordinates must be finite; NaN/Inf cannot be located in a mesh.")
    geometric_dimension = int(domain.geometry.dim)
    storage_dimension = int(domain.geometry.x.shape[1])
    if selected.shape[1] == storage_dimension:
        return np.ascontiguousarray(selected)
    if selected.shape[1] != geometric_dimension:
        raise ValueError(
            "Point coordinates must match the mesh geometric dimension "
            f"{geometric_dimension}."
        )
    coordinates = np.zeros(
        (selected.shape[0], storage_dimension),
        dtype=domain.geometry.x.dtype,
    )
    coordinates[:, :geometric_dimension] = selected
    return coordinates


def _require_collective_points(points: np.ndarray, comm) -> None:
    digest = sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    identity = (tuple(int(value) for value in points.shape), digest)
    identities = _mpi_collectives.object_allgather(comm, identity)
    if any(item != identities[0] for item in identities[1:]):
        raise ValueError(
            "sample_points requires identical coordinates on every MPI rank."
        )


def _locate(domain, coordinates, selected_padding, selected_missing):
    comm = domain.comm
    point_count = len(coordinates)
    topology = domain.topology
    owned_count = int(topology.index_map(topology.dim).size_local)

    def locate_owned():
        local_cells = np.full(point_count, -1, dtype=np.int32)
        if owned_count and point_count:
            owned = np.arange(owned_count, dtype=np.int32)
            tree = geometry_api.bb_tree(domain, topology.dim, padding=selected_padding, entities=owned)
            candidates = geometry_api.compute_collisions_points(tree, coordinates)
            hits = geometry_api.compute_colliding_cells(domain, candidates, coordinates)
            # An empty point has no links, so skipping its repeated offset
            # leaves the same interval for each nonempty point.
            found = np.diff(hits.offsets) > 0
            if found.any():
                local_cells[found] = np.minimum.reduceat(hits.array, hits.offsets[:-1][found])
        return local_cells

    local_cells = collective_call(locate_owned, comm=comm, label="AFM-POINT-LOCATION")

    local_owner = np.where(local_cells >= 0, comm.rank, comm.size).astype(np.int32)
    owner = np.empty_like(local_owner)
    comm.Allreduce(local_owner, owner, op=MPI.MIN)
    missing_indices = np.flatnonzero(owner == comm.size)
    if missing_indices.size and selected_missing == "raise":
        listed = ", ".join(str(int(index)) for index in missing_indices[:8])
        from ..validation import ValidationReport, issue
        ValidationReport.from_issues((issue("AFM-POINT-OUTSIDE", "observation.points",
            f"sample_points could not locate point indices [{listed}] in the mesh.",
            hint="Check point units and reference coordinates; use missing='nan' only when incomplete coverage is intentional.",
            missing_indices=missing_indices.tolist()),), scope="result_observation").raise_if_errors()

    return owner, local_cells, missing_indices


def _evaluate(function, coordinates, located, selection, return_info):
    point_count = len(coordinates)
    comm = function.function_space.mesh.comm
    owner, local_cells, missing_indices = located
    value_shape = tuple(getattr(function, "ufl_shape", ()))
    value_size = int(np.prod(value_shape, dtype=int)) if value_shape else 1
    local_values = np.zeros(
        (point_count, value_size),
        dtype=function.x.array.dtype,
    )
    selected = np.flatnonzero(owner == comm.rank)
    if point_count:
        function.x.scatter_forward()

    def evaluate_owned():
        if not selected.size:
            return
        from ..elements._composite_tet_dolfinx import is_composite_space, interpolation_weights
        if is_composite_space(function.function_space):
            V = function.function_space
            evaluated = np.array([
                interpolation_weights(V, int(local_cells[i]), coordinates[i])
                @ function.x.array.reshape(-1, value_size)[V.dofmap.cell_dofs(local_cells[i])]
                for i in selected
            ]).reshape(selected.size, value_size)
        else:
            evaluated = np.asarray(
                function.eval(coordinates[selected], local_cells[selected])
            ).reshape(selected.size, value_size)
        local_values[selected] = evaluated

    collective_call(evaluate_owned, comm=comm, label="AFM-POINT-EVALUATION")
    values = np.empty_like(local_values)
    comm.Allreduce(local_values, values, op=MPI.SUM)
    if missing_indices.size:
        values[missing_indices] = np.nan
    shaped = values.reshape((point_count, *value_shape)) if value_shape else values[:, 0]
    if selection is not None:
        shaped = shaped[(slice(None), *selection)]
    if return_info:
        return PointSample(coordinates, shaped, owner < comm.size,
                           np.all(np.isfinite(shaped.reshape(point_count, 1 if selection is not None else value_size)), axis=1))
    return shaped



def _function(field):
    from .core import FieldResult

    return field_api.unwrap(field.field if isinstance(field, FieldResult) else field)


def _field_layout(function):
    """Rank-invariant field layout, checked before any ghost exchange."""
    space = function.function_space
    dofs = space.dofmap
    return (tuple(function.ufl_shape), function.x.array.dtype.str, repr(space.ufl_element()),
            dofs.index_map_bs, dofs.index_map.size_global)


def probe(field, *, at, padding: float = 1.0e-10):
    """Return one scalar, vector, or tensor field value at a physical point."""

    function = field_api.unwrap(field)
    # Keep validation inside the collective sampler. A malformed probe
    # on one rank must not leave the other ranks entering point location.
    value = sample_points(function, [at], padding=padding)[0]
    return value.item() if np.asarray(value).ndim == 0 else np.asarray(value).copy()


def sample_points(
    field,
    points,
    *,
    padding: float = 1.0e-10,
    missing: str = "raise",
    return_info: bool = False,
    component=None,
    study=None,
) -> np.ndarray | PointSample | dict[str, np.ndarray | PointSample]:
    """Evaluate a finite-element field at common physical points under MPI.

    For several fields on one mesh, pass a nonempty mapping such as
    {"U": displacement, "P": pressure}. One search locates all probes;
    the result has the same keys. Select individual components from the
    returned arrays. No mesh or solution is cached across calls.

    Every rank must call this function with identical point coordinates.  One
    deterministic rank evaluates each point in an owned cell, then the values
    are shared collectively.  For discontinuous fields, a point exactly on an
    interelement boundary uses the lowest-rank, lowest-local-cell candidate;
    sample inside the intended cell when a one-sided value is required.
    Use component="ZZ" with an axisymmetric FieldResult or supply study=...
    for a raw field. Integer and tuple component indices are also accepted.
    """

    from .core import FieldResult
    from ._components import component_index

    grouped = isinstance(field, Mapping)
    items = tuple(field.items()) if grouped else ((None, field),)
    if not items:
        raise ValueError("sample_points requires at least one field.")
    # An artifact-only entry can precede a live one. Use the live mesh
    # communicator to report that error collectively, regardless of order.
    for _, value in items:
        domain = getattr(getattr(_function(value), "function_space", None), "mesh", None)
        if domain is not None:
            break
    else:
        raise ValueError("sample_points requires at least one live field.")
    comm = domain.comm
    contract = None
    try:
        if grouped and component is not None:
            raise ValueError("Select components after sampling a mapping of fields.")
        selection = None if component is None else component_index(field, component, study=study)
        functions = {}
        for key, value in items:
            if grouped and (not isinstance(key, str) or not key):
                raise ValueError("Use nonempty string field names.")
            if isinstance(value, FieldResult) and value.location == "quadrature_points":
                raise ValueError("Quadrature fields require explicit recovery before spatial sampling.")
            f = _function(value)
            if not hasattr(f, "function_space") or not hasattr(f, "x"):
                raise ValueError(f"Expected a live field for {key!r}.")
            if f.function_space.mesh is not domain:
                raise ValueError("All fields must share the same mesh.")
            functions[key] = f
        selected_padding = float(padding)
        if not np.isfinite(selected_padding) or selected_padding < 0.0:
            raise ValueError("sample_points padding must be finite and non-negative.")
        selected_missing = str(missing).lower()
        if selected_missing not in {"raise", "nan"}:
            raise ValueError("sample_points missing must be 'raise' or 'nan'.")
        coordinates = _point_array(points, domain)
        if comm.size > 1:
            layout = tuple((key, _field_layout(f)) for key, f in functions.items())
            contract = (selected_missing, selected_padding, layout, selection)
        coordinate_error = None
    except (AttributeError, TypeError, ValueError) as exc:
        coordinate_error = str(exc)
    reports = _mpi_collectives.object_allgather(comm, (coordinate_error, contract))
    if any(error is not None for error, _ in reports):
        raise ValueError("sample_points: " + "; ".join(
            f"rank {rank}: {error}" for rank, (error, _) in enumerate(reports)
            if error is not None))
    if any(other != contract for _, other in reports):
        raise ValueError("AFM-POINT-CONTRACT: missing policy, padding, field layout, scalar dtype "
                         "and component must agree on every rank. Check field names and order.")
    _require_collective_points(coordinates, comm)
    located = _locate(domain, coordinates, selected_padding, selected_missing)
    samples = {key: _evaluate(f, coordinates, located, selection, return_info)
               for key, f in functions.items()}
    return samples if grouped else samples[None]
