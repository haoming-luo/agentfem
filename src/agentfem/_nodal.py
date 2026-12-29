# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Identity-preserving selection of owned nodal degrees of freedom."""

from dataclasses import dataclass
import numpy as np
from mpi4py import MPI
from . import fields


@dataclass(frozen=True)
class NodalSelection:
    """A small set of physical nodes, not a nearest-node approximation.

    Source labels require a source table whose order is the mesh input order.
    Spatial selection must match exactly one global node within tolerance.
    Coincident seam nodes must instead be selected by input identity.
    """

    labels: tuple[int, ...] = ()
    source: object = None
    points: tuple[tuple[float, ...], ...] = ()
    tolerance: float = 1e-10

    def __post_init__(self):
        if bool(self.labels) == bool(self.points):
            raise ValueError("AFM-NODE-SELECTION: choose source labels or points.")
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("AFM-NODE-SELECTION: tolerance must be positive.")
        if self.labels and (
            self.source is None or len(set(self.labels)) != len(self.labels)
        ):
            raise ValueError(
                "AFM-NODE-SELECTION: unique labels and source table required."
            )
        if self.points and (
            len(set(self.points)) != len(self.points)
            or any(
                len(p) not in (2, 3) or not np.all(np.isfinite(p)) for p in self.points
            )
        ):
            raise ValueError(
                "AFM-NODE-SELECTION: finite distinct coordinates required."
            )

    def summary(self):
        return {
            "kind": "nodal_selection",
            "labels": list(self.labels),
            "coordinates": [self.source.coordinate(i).tolist() for i in self.labels]
            if self.labels
            else [list(p) for p in self.points],
            "tolerance": self.tolerance,
            "matching": "unique_node_not_nearest",
        }

    def bind(self, target):
        return self._bind_space(fields.unwrap(target).function_space, displacement=True)

    def _bind_space(self, V, *, displacement=False):
        """Shared unique owner lookup, including blocks with rotational DOFs."""
        coords = V.tabulate_dof_coordinates()
        n = V.dofmap.index_map.size_local
        bs = V.dofmap.index_map_bs
        if V.dofmap.bs != bs or (displacement and bs != V.mesh.geometry.dim):
            raise ValueError("AFM-NODE-SPACE: blocked nodal displacement required.")
        from .provenance import collective_call, collective_canonical_record

        summary = collective_call(
            self.summary, comm=V.mesh.comm, label="Nodal selection"
        )
        if V.mesh.comm.size > 1:
            collective_canonical_record(summary, comm=V.mesh.comm, label="Nodal selection")

        def prepare_identity():
            source_ids = None
            if self.labels:
                from .spaces import _owned_vertex_ids

                try:
                    return _owned_vertex_ids(V)
                except NotImplementedError:
                    # Higher-order fields can have nodes absent in the geometry.
                    pass
                source_ids = np.full(n, -1, dtype=np.int64)
                g = V.mesh.geometry
                nc = V.mesh.topology.index_map(V.mesh.topology.dim)
                for cell in range(nc.size_local + nc.num_ghosts):
                    gd = g.dofmaps[0][cell]
                    for d in V.dofmap.cell_dofs(cell):
                        if d >= n:
                            continue
                        match = np.flatnonzero(
                            np.linalg.norm(g.x[gd] - coords[d], axis=1)
                            <= self.tolerance
                        )
                        if len(match) == 0:
                            # Enriched field nodes need not carry a geometry label.
                            continue
                        if len(match) != 1:
                            raise ValueError(
                                "AFM-NODE-IDENTITY: field node lacks unique input geometry identity; use matching geometry order."
                            )
                        node = int(g.input_global_indices[gd[match[0]]])
                        if source_ids[d] not in (-1, node):
                            raise ValueError(
                                "AFM-NODE-IDENTITY: inconsistent source identity."
                            )
                        source_ids[d] = node
            return source_ids

        def select():
            source_ids = prepare_identity()
            points = np.zeros((len(summary["coordinates"]), 3))
            for row, xyz in zip(points, summary["coordinates"], strict=True):
                row[:len(xyz)] = xyz
            if source_ids is None:
                selected, counts = _match_nodes(coords[:n], points, self.tolerance)
                owned = selected[counts == 1]
                if len(owned) > 1 and np.unique(owned).size != len(owned):
                    raise ValueError("AFM-NODE-SELECTION: distinct positions selected the same node.")
                return selected, counts

            requested = [self.source.index(label) for label in self.labels]
            order = np.argsort(source_ids)
            sorted_ids = source_ids[order]
            starts = np.searchsorted(sorted_ids, requested)
            counts = np.searchsorted(sorted_ids, requested, side="right") - starts
            indices = np.full(len(points), -1, dtype=np.int64)
            found = counts == 1
            indices[found] = order[starts[found]]
            distance = np.linalg.norm(coords[indices[found]] - points[found], axis=1)
            if np.any(distance > self.tolerance):
                raise ValueError("AFM-NODE-IDENTITY: source order/coordinates disagree with mesh.")
            return indices, counts

        selected, local = collective_call(select, comm=V.mesh.comm, label="Nodal identity")
        totals = local
        if V.mesh.comm.size > 1:
            V.mesh.comm.Allreduce(MPI.IN_PLACE, totals, op=MPI.SUM)
        invalid = np.flatnonzero(totals != 1)
        if invalid.size:
            raise ValueError(
                f"AFM-NODE-SELECTION: expected one global owner, found {totals[invalid[0]]}; "
                "use labels for coincident nodes."
            )
        return V, tuple(map(int, selected))


def _match_nodes(coords, points, tolerance):
    """Use a spatial index only for batches. Check the exact original 2-norm."""
    selected = np.full(len(points), -1, dtype=np.int64)
    counts = np.zeros(len(points), dtype=np.int64)
    # Building a tree costs O(n log n); direct scans suit a few supports.
    tree = None
    if len(coords) and len(points) > len(coords).bit_length():
        from scipy.spatial import cKDTree

        tree = cKDTree(coords)
    if tree is not None:
        # The box includes every possible match; the Euclidean check below
        # excludes its corners, including near-ties at the tolerance boundary.
        candidates = tree.query_ball_point(points, tolerance, p=np.inf)
    for i, point in enumerate(points):
        rows = coords if tree is None else coords[candidates[i]]
        match = np.flatnonzero(np.linalg.norm(rows - point, axis=1) <= tolerance)
        counts[i] = match.size
        if match.size:
            selected[i] = match[0] if tree is None else candidates[i][match[0]]
    return selected, counts


def _static_vertex_form(target, loads):
    """Represent point work on mesh vertices, without spreading it over facets."""
    import ufl
    from dolfinx import fem

    # The force lives on translational nodes, not on rotation DOFs. Bind
    # in the collapsed space, but test against the original mixed field.
    shell = getattr(target, "kind", None) == "shell"
    displacement = target.displacement.collapse() if shell else target
    space = fields.unwrap(displacement).function_space
    element = space.ufl_element()
    if (element.family_name != "P" or element.discontinuous
            or space.dofmap.index_map_bs != space.mesh.geometry.dim):
        raise ValueError("AFM-NODAL-FORCE: use a continuous Lagrange displacement field.")
    topology = space.mesh.topology
    topology.create_connectivity(0, topology.dim)
    vertices = topology.index_map(0)
    ids = np.arange(vertices.size_local + vertices.num_ghosts, dtype=np.int32)
    vertex_dofs = fem.locate_dofs_topological(space, 0, ids, remote=False)
    force = fem.Function(space)
    values = force.x.array.reshape(-1, space.dofmap.index_map_bs)
    for load in loads:
        bound = load.bind(displacement)
        owned = np.asarray([i for i in bound.indices if i >= 0], dtype=np.int32)
        if space.mesh.comm.allreduce(not np.isin(owned, vertex_dofs).all(), op=MPI.LOR):
            raise ValueError("AFM-NODAL-FORCE: linear static forces require mesh vertices.")
        # The static step updates registered amplitudes to the end of the
        # load interval before lowering. The vector snapshots that state.
        np.add.at(values, owned, np.asarray(load.value) * load._scale)
    force.x.scatter_forward()
    test = ufl.split(target.test)[0] if shell else target.test
    return ufl.inner(force, test) * ufl.dP(domain=space.mesh)


def nodal_selection(*, labels=(), source=None, at=None, tolerance=1e-10):
    points = ()
    if at is not None:
        a = np.asarray(at, dtype=float)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2:
            raise ValueError(
                "AFM-NODE-SELECTION: coordinates must be one point or a point array."
            )
        points = tuple(tuple(float(x) for x in p) for p in a)
    raw = np.atleast_1d(labels)
    if any(not np.isfinite(float(x)) or int(x) != float(x) for x in raw):
        raise ValueError("AFM-NODE-SELECTION: source labels must be integers.")
    return NodalSelection(tuple(int(x) for x in raw), source, points, float(tolerance))
