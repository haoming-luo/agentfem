# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit nodal snapshots on nonmatching affine simplex meshes."""

from hashlib import sha256

import numpy as np
from dolfinx import fem
from mpi4py import MPI

from ._coordinate_identity import has_duplicate_coordinates
from ._mpi_collectives import object_allgather, object_allreduce
from .provenance import collective_call, content_fingerprint

_LABEL = "AFM-NODAL-TRANSFER"
_TOL = 1e-12


def _layout(space):
    """Runtime invalidator, deliberately specific to the current partition."""
    g = space.mesh.geometry
    digest = sha256(str(space.ufl_element()).encode())
    for data in (g.x, g.dofmaps[0], space.dofmap.list):
        values = np.ascontiguousarray(data)
        digest.update(str((values.shape, values.dtype)).encode())
        digest.update(memoryview(values).cast("B") if values.size else b"")
    return digest.hexdigest()


def _partition_layout(space):
    return str(space.ufl_element()), _layout(space)


def _layout_id(partitions):
    """One digest shared by serial model outputs and transfer evidence."""
    return content_fingerprint(list(partitions))


def _validate(field):
    if not isinstance(field, fem.Function):
        raise TypeError("Expected a nodal function.")
    space = field.function_space
    grid = space.mesh
    g = grid.geometry
    d = grid.topology.dim
    if (
        d != g.dim
        or d not in (2, 3)
        or len(g.cmaps) != 1
        or grid.topology.cell_name() not in ("triangle", "tetrahedron")
        or g.cmaps[0].degree != 1
    ):
        raise ValueError("Require a full-dimensional affine simplex mesh.")
    element = space.ufl_element()
    if (
        space.component()
        or len(field.ufl_shape) > 1
        or element.family_name != "P"
        or element.discontinuous
        or element.degree not in (1, 2)
        or not space.element.interpolation_ident
        or space.dofmap.index_map_bs != int(np.prod(field.ufl_shape))
    ):
        raise ValueError("Require a continuous scalar or blocked vector P1/P2 field.")
    if field.x.array.dtype != np.float64 or g.x.dtype != np.float64:
        raise ValueError("Nodal transfer requires real float64 fields and geometry.")
    if not np.isfinite(g.x).all():
        raise ValueError("Found non-finite coordinates.")
    if d == 2 and np.any(g.x[:, 2] != 0):
        raise ValueError("Expected a planar affine simplex mesh in the xy plane.")
    # A cell with an almost singular coordinate map cannot support a reliable
    # inverse. This is a roundoff guard, not a mesh quality assessment.
    cells = g.dofmaps[0]
    for start in range(0, len(cells), 16384):
        vertices = g.x[cells[start : start + 16384], :d]
        edges = vertices[:, 1:] - vertices[:, :1]
        scale = np.max(np.abs(edges), axis=(1, 2))
        if (
            not np.isfinite(scale).all()
            or np.any(scale <= 0)
            or np.any(np.abs(np.linalg.det(edges / scale[:, None, None])) < _TOL)
        ):
            raise ValueError("Degenerate simplex geometry.")
    return _partition_layout(space)


def _distinct_vertices(grid):
    """Route equal *owned* points together, not all points to every rank."""
    comm = grid.comm
    points = grid.geometry.x[: grid.geometry.index_map().size_local]
    if comm.size > 1:
        # Hashes choose destinations only; compare the complete xyz records.
        # Canonicalize signed zero. Mix mantissas before reducing modulo P.
        bits = np.where(points == 0.0, 0.0, points).view(np.uint64)
        key = (
            bits[:, 0]
            ^ (bits[:, 1] * np.uint64(0x9E3779B97F4A7C15))
            ^ (bits[:, 2] * np.uint64(0xBF58476D1CE4E5B9))
        )
        key ^= key >> 32
        key *= np.uint64(0xBF58476D1CE4E5B9)
        owners = (key ^ (key >> 29)) % comm.size
        counts = 3 * np.bincount(owners.astype(np.intp), minlength=comm.size)
        receive = np.empty_like(counts)
        comm.Alltoall(counts, receive)
        sent = np.ascontiguousarray(points[np.argsort(owners)])
        received = np.empty((int(receive.sum()) // 3, 3))
        comm.Alltoallv([sent, counts, MPI.DOUBLE], [received, receive, MPI.DOUBLE])
        points = received
    if object_allreduce(comm, has_duplicate_coordinates(points), op=MPI.LOR):
        raise ValueError(
            f"{_LABEL}: coincident mesh vertices require explicit side identity."
        )


def _coverage(data, source_mesh, count):
    """DOLFINx 0.11 may assign a *closest* candidate. Check its pullback."""
    if data.src_owner.size != count or np.any(data.src_owner < 0):
        raise ValueError("Target interpolation point outside source mesh (unowned).")
    d = source_mesh.topology.dim
    cells = data.dest_cells
    x = data.dest_points.reshape(-1, 3)
    conn = source_mesh.geometry.dofmaps[0]
    if len(cells) != len(x) or np.any(cells < 0) or np.any(cells >= len(conn)):
        raise ValueError("Invalid interpolation cells.")
    worst = 0.0
    for start in range(0, len(cells), 16384):
        batch = slice(start, start + 16384)
        vertices = source_mesh.geometry.x[conn[cells[batch]], :d]
        edges = vertices[:, 1:] - vertices[:, :1]
        delta = x[batch, :d] - vertices[:, 0]
        xi = np.linalg.solve(edges.swapaxes(-1, -2), delta[..., None])[..., 0]
        if not np.isfinite(xi).all():
            raise ValueError("Non-finite pullback.")
        worst = max(worst, float(-xi.min()), float(xi.sum(axis=1).max() - 1.0))
    if worst > _TOL:
        raise ValueError(
            "Target interpolation point outside source simplex (extrapolation)."
        )
    return worst


class NodalTransfer:
    """A fixed-geometry interpolation plan returned by fields.nodal_transfer."""

    def __init__(self, source, target):
        self._source = source
        self._target = target.function_space
        dest = self._target.mesh
        comm = dest.comm

        def validate():
            left, right = _validate(source), _validate(target)
            src = source.function_space.mesh
            if MPI.Comm.Compare(comm, src.comm) not in (MPI.IDENT, MPI.CONGRUENT):
                raise ValueError("Require communicators with identical rank order.")
            if (
                src.geometry.dim != dest.geometry.dim
                or source.ufl_shape != target.ufl_shape
            ):
                raise ValueError("Require matching geometry dimension and value shape.")
            return left, right, src is dest

        left, right, same = collective_call(validate, comm=comm, label=_LABEL)
        signatures = object_allgather(comm, (left, right, same))
        if any((a[0], b[0], s) != (left[0], right[0], same) for a, b, s in signatures):
            raise ValueError(f"{_LABEL}: spaces differ across ranks.")
        self._layouts = (left[1], right[1])
        v = source.function_space
        _distinct_vertices(v.mesh)
        if not same:
            _distinct_vertices(dest)
        n = dest.topology.index_map(dest.topology.dim).size_local
        self._cells = np.arange(n, dtype=np.int32)
        self._map = fem.create_interpolation_data(self._target, v, self._cells)
        count = n * len(self._target.element.interpolation_points)
        err = collective_call(
            lambda: _coverage(self._map, v.mesh, count), comm=comm, label=_LABEL
        )
        checked = object_allreduce(comm, count, op=MPI.SUM)
        if not checked or checked != object_allreduce(
            comm, len(self._map.dest_cells), op=MPI.SUM
        ):
            raise ValueError(f"{_LABEL}: interpolation point inventory mismatch.")
        self._identity = {
            "kind": "nonmatching_affine_nodal",
            "scope": "interpolation_points_only",
            "partition_specific": True,
            "source_layout": _layout_id(a for a, b, s in signatures),
            "target_layout": _layout_id(b for a, b, s in signatures),
            "checked_points": checked,
            "max_reference_violation": object_allreduce(comm, err, op=MPI.MAX),
            "reference_tolerance": _TOL,
        }

    def summary(self):
        """Report point coverage and runtime layouts, not solution identity."""
        return dict(self._identity)

    def apply(self):
        """Interpolate current owner values. Neither input field is mutated."""
        from .fields import wrap

        comm = self._target.mesh.comm
        v = self._source.function_space

        def stage():
            if (_layout(v), _layout(self._target)) != self._layouts:
                raise ValueError("Mesh or DOF layout changed; rebuild nodal transfer.")
            n = v.dofmap.index_map.size_local * v.dofmap.index_map_bs
            values = self._source.x.array[:n]
            if not np.isfinite(values).all():
                raise ValueError("Found non-finite source values.")
            return values

        # DOLFINx allocates a communicating scatterer with a new function.
        # No rank may allocate until every rank has accepted its own values.
        values = collective_call(stage, comm=comm, label=_LABEL)
        owned = fem.Function(v, dtype=np.float64)
        owned.x.array[: values.size] = values
        result = fem.Function(self._target, dtype=np.float64)
        result.x.array[:] = np.nan
        owned.x.scatter_forward()
        result.interpolate_nonmatching(owned, self._cells, self._map)
        result.x.scatter_forward()
        finite = bool(np.isfinite(result.x.array).all())
        if not object_allreduce(comm, finite, op=MPI.LAND):
            raise ValueError(f"{_LABEL}: non-finite interpolation result.")
        return wrap(result)
