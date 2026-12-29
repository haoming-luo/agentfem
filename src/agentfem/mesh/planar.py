# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Planar, matching TRI6 / QUAD8 patches. Vertex identity defines continuity."""

from collections import Counter
from dataclasses import dataclass, field
from math import atan2, cos, hypot, sin

import numpy as np


def _key(i, j):
    return (i, j) if i < j else (j, i)


def _cells(conn, n, xy):
    if conn is None:
        return np.empty((0, n), dtype=int)
    a = np.asarray(conn)
    if (a.ndim != 2 or a.shape[1] != n or a.dtype.kind not in "iu"
            or np.any(a < 0) or np.any(a >= len(xy))):
        raise ValueError(f"Expected valid cycles of {n} vertex indices.")
    p = xy[a]
    e = np.roll(p, -1, axis=1)-p
    f = np.roll(e, -1, axis=1)
    cross = e[:, :, 0]*f[:, :, 1] - e[:, :, 1]*f[:, :, 0]
    if not np.all(np.all(cross > 0, axis=1) | np.all(cross < 0, axis=1)):
        raise ValueError("Cell corners must define strictly convex perimeter cycles.")
    a = a.astype(int, copy=True)
    a[cross[:, 0] < 0] = a[cross[:, 0] < 0, ::-1]
    return a


def _arc(start, end, center, n):
    # Project the nominal centre to the perpendicular bisector, including
    # the slight perturbation permitted at the two ends of an open fan.
    chord = (end-start)/hypot(*(end-start))
    origin = center+(((end+start)/2-center) @ chord)*chord
    x, y = start-origin
    X, Y = end-origin
    z = x*Y-X*y
    theta = atan2(abs(z), x*X+y*Y)
    # A quarter turn preserves the radius. Dividing by sin(theta) instead
    # loses precision for a nearly semicircular arc.
    tx, ty = (-y, x) if z > 0 else (y, -x)
    yield start
    for i in range(1, n):
        w = theta*i/n
        yield np.array([origin[0]+cos(w)*x+sin(w)*tx, origin[1]+cos(w)*y+sin(w)*ty])


def circular_arc(start, end, *, center, divisions, center_tolerance=0.):
    """Coordinates on a minor arc, both ends included, in the given order.

    For rounded CAD dimensions allow a centre shift up to center_tolerance
    (length units) along the chord. A diameter needs an intermediate point.
    """
    points = np.asarray([start, end, center], dtype=float)
    if (points.shape != (3, 2) or not np.isfinite(points).all()
            or not isinstance(divisions, (int, np.integer)) or isinstance(divisions, bool)
            or divisions < 1 or not np.isfinite(center_tolerance) or center_tolerance < 0):
        raise ValueError("Supply finite planar points, positive divisions and nonnegative tolerance.")
    a, b, o = points
    d = b-a
    length = hypot(*d)
    tol = 64*np.finfo(float).eps*np.max(abs(points))
    if length <= tol or abs(np.array([-d[1], d[0]]) @ (o-a)) <= length*tol:
        raise ValueError("Arc requires distinct ends and a noncollinear center.")
    if abs(d @ ((a+b)/2-o)) > length*(center_tolerance+tol):
        raise ValueError("Center correction exceeds center_tolerance.")
    return np.array([*_arc(a, b, o, divisions), b])


def _stitch(xy, inner, outer):
    # Local shortest diagonal works for different numbers of edges per ring.
    i = j = 0
    while i+1 < len(inner) or j+1 < len(outer):
        p, q = inner[i], outer[j]
        if i+1 == len(inner) or (j+1 < len(outer) and
                np.linalg.norm(xy[p]-xy[outer[j+1]]) <= np.linalg.norm(xy[q]-xy[inner[i+1]])):
            yield [p, outer[j+1], q]
            j += 1
        else:
            yield [p, inner[i+1], q]
            i += 1


@dataclass(frozen=True)
class PlanarPatch:
    """Conforming planar mesh in perimeter order, using zero-based corner IDs.

    Supply triangles, quadrilaterals, or both. Optional edge_midpoints maps
    pairs of vertex IDs to physical quadratic midpoints. Never merge distinct
    vertex IDs by coordinate: coincident free faces may be intentional.
    Provide a matching mesh without overlaps, hanging nodes, or T-junctions.
    """

    coordinates: np.ndarray
    triangles: np.ndarray | None = None
    quadrilaterals: np.ndarray | None = None
    edge_midpoints: dict = field(default_factory=dict)

    def __post_init__(self):
        xy = np.asarray(self.coordinates, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
            raise ValueError("Expected finite planar coordinates.")
        tri = _cells(self.triangles, 3, xy)
        quad = _cells(self.quadrilaterals, 4, xy)
        used = np.unique(np.r_[tri.ravel(), quad.ravel()])
        if len(used) == 0 or len(used) != len(xy):
            raise ValueError("Provide cells using every vertex of the planar patch.")
        counts = Counter()
        for conn in (tri, quad):
            counts.update((i, j) for row in conn for i, j in zip(row, np.roll(row, -1)))
        if max(counts.values()) > 1:
            raise ValueError("Non-manifold or overlapping cells share an oriented edge.")
        mids = {}
        for (i, j), x in self.edge_midpoints.items():
            key = _key(i, j)
            if (key in mids or not ((i, j) in counts or (j, i) in counts)
                    or np.shape(x) != (2,) or not np.isfinite(x).all()):
                raise ValueError("Each quadratic midpoint must identify a unique existing edge.")
            mids[key] = np.asarray(x, dtype=float)
        object.__setattr__(self, "coordinates", xy.copy())
        object.__setattr__(self, "triangles", tri)
        object.__setattr__(self, "quadrilaterals", quad)
        object.__setattr__(self, "edge_midpoints", mids)

    def stitch_fan(self, *, center, radii, rays, divisions, tolerance):
        """Fill a circular or slotted sector bounded by matching exterior edges.

        Ordered unit rays delimit arcs of less than pi, all in the same sense.
        Repeat the first ray to close a disk. divisions gives the number of
        segments per arc on each radius. The outer ring must match patch
        vertices and boundary edges uniquely within the absolute tolerance.
        """
        origin, radii, rays = (np.asarray(v, dtype=float) for v in (center, radii, rays))
        div = np.asarray(divisions)
        if (origin.shape != (2,) or not np.isfinite(origin).all() or radii.ndim != 1
                or not len(radii) or not np.all(np.diff(np.r_[0., radii]) > 0.)
                or not np.isfinite(radii).all() or div.shape != radii.shape
                or div.dtype.kind not in "iu" or div.min() < 1
                or rays.ndim != 2 or rays.shape[1] != 2 or len(rays) < 2
                or not np.allclose(np.linalg.norm(rays, axis=1), 1., atol=1.e-9, rtol=0.)
                or not np.isfinite(tolerance) or tolerance <= 0):
            raise ValueError("Specify valid unit rays, increasing radii and positive divisions.")
        turns = np.arctan2(rays[:-1, 0]*rays[1:, 1] - rays[:-1, 1]*rays[1:, 0],
                           np.sum(rays[1:]*rays[:-1], axis=1))
        if (not (np.all(turns > 0.) or np.all(turns < 0.)) or np.max(abs(turns)) >= np.pi
                or abs(turns.sum()) > 2*np.pi+1.e-12):
            raise ValueError("Fan sectors must progress consistently without overlap.")
        closed = np.array_equal(rays[0], rays[-1])
        xy = list(self.coordinates)
        triangles = self.triangles.tolist()
        tip = len(xy)
        xy.append(origin)
        mids = self.edge_midpoints.copy()
        old, k = [], 0  # previous ring and its subdivision count, empty at the tip
        for ir, (r, n) in enumerate(zip(radii, div)):
            ends = origin+r*rays
            pts = [p for a, b in zip(ends, ends[1:]) for p in _arc(a, b, origin, n)]
            if not closed:
                pts.append(ends[-1])
            if ir+1 < len(radii):
                ids = list(range(len(xy), len(xy)+len(pts)))
                xy.extend(pts)
            else:
                from scipy.spatial import cKDTree
                matches = cKDTree(self.coordinates).query_ball_point(pts, tolerance)
                if any(len(row) != 1 for row in matches):
                    raise ValueError("Each outer arc vertex must match a unique patch vertex.")
                ids = [row[0] for row in matches]
                if len(set(ids)) != len(ids):
                    raise ValueError("Distinct rays must not merge at the outer boundary.")
                exterior = Counter(_key(i, j) for cells in (self.triangles, self.quadrilaterals)
                                   for row in cells for i, j in zip(row, np.roll(row, -1)))
            if closed:
                ids.append(ids[0])
            for i, j in zip(ids, ids[1:]):
                key = _key(i, j)
                if ir+1 == len(radii) and exterior[key] != 1:
                    raise ValueError("Outer fan edge is not an existing boundary edge.")
                v = (xy[i]+xy[j])/2-origin
                x = origin+r*v/np.linalg.norm(v)
                if key in mids and np.linalg.norm(mids[key]-x) > tolerance:
                    raise ValueError("Inconsistent curved edge on fan interface.")
                mids[key] = x
            if not old:
                triangles.extend([tip, j, i] for i, j in zip(ids, ids[1:]))
            else:
                for j in range(len(rays)-1):
                    triangles.extend(_stitch(xy, old[j*k:(j+1)*k+1], ids[j*n:(j+1)*n+1]))
            old, k = ids, n
        return PlanarPatch(xy, triangles, self.quadrilaterals, mids)

    def quadratic(self):
        """Build serial P2 triangle and S2 quadrilateral blocks sharing edge IDs."""
        import basix
        from mpi4py import MPI
        from . import from_arrays

        nodes = list(self.coordinates)
        mids, counts = {}, Counter()
        offsets = {}
        for kind, cells in (("triangle", self.triangles), ("quadrilateral", self.quadrilaterals)):
            if not len(cells):
                continue
            # Input perimeter order -> Basix tensor-product order.
            if kind == "quadrilateral":
                cells = cells[:, [0, 1, 3, 2]]
            cell = basix.CellType[kind]
            rows = []
            for corners in cells:
                row = list(corners)
                for i, j in basix.topology(cell)[1]:
                    edge = _key(corners[i], corners[j])
                    if edge not in mids:
                        mids[edge] = len(nodes)
                        nodes.append(self.edge_midpoints.get(
                            edge, (nodes[edge[0]]+nodes[edge[1]])*.5))
                    row.append(mids[edge])
                    counts[edge] += 1
                rows.append(row)
            offsets[kind] = np.asarray(rows)
        xy = np.asarray(nodes)
        blocks = {}
        for kind, rows in offsets.items():
            ids, local = np.unique(rows, return_inverse=True)
            local = local.reshape(rows.shape)
            coordinates = xy[ids]
            if kind == "quadrilateral":
                # Q2 map at the centre is fixed by the S2 nodal interpolation.
                centers = xy[rows[:, 4:]].sum(1)/2-xy[rows[:, :4]].sum(1)/4
                local = np.column_stack((local, len(ids)+np.arange(len(rows))))
                coordinates = np.vstack((coordinates, centers))
            _check_mapping(basix.CellType[kind], coordinates, local)
            grid = from_arrays(cells=local, coordinates=coordinates, cell_type=kind,
                               geometry_degree=2, comm=MPI.COMM_SELF)
            # Input geometry indices survive DOLFINx cell/DOF permutations.
            geom = grid.geometry
            source = geom.input_global_indices[geom.dofmaps[0][:, :rows.shape[1]]]
            blocks[kind] = (grid, ids[source])
        return QuadraticPatch(xy, blocks, frozenset(edge for edge in counts if counts[edge] == 1))


@dataclass(frozen=True)
class QuadraticPatch:
    """Physical nodal coordinates, per-cell node maps, and true exterior edges."""

    coordinates: np.ndarray
    blocks: dict
    exterior: frozenset


class PolygonPatch:
    """Serial matching mesh of strictly convex cells with straight sides.

    Supply perimeter cycles, one vertex ID per corner. As for PlanarPatch,
    the caller provides a mesh without T-junctions or overlapping interiors.
    A linear triangulation carries boundary data and display fields only.
    """

    def __init__(self, coordinates, cells):
        from mpi4py import MPI
        from . import from_arrays

        xy = np.array(coordinates, dtype=float, copy=True)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite planar coordinates.")
        groups = {}
        for row in cells:
            if not 3 <= len(row) <= 14:
                raise ValueError("Use 3 to 14 vertices per polygon.")
            groups.setdefault(len(row), []).append(row)
        if not groups:
            raise ValueError("Empty polygon mesh.")
        self.cells = {n: _cells(rows, n, xy) for n, rows in groups.items()}
        edges = set()
        triangles = []
        for n, rows in self.cells.items():
            # Local turning tests alone would admit self-intersecting stars.
            p = xy[rows]
            for j in range(n):
                a = p[:, (j+1)%n]-p[:, j]
                b = p[:, [(j+i)%n for i in range(2, n)]]-p[:, j:j+1]
                if np.any(a[:, None, 0]*b[:, :, 1] <= a[:, None, 1]*b[:, :, 0]):
                    raise ValueError("Expected strictly convex simple polygons.")
            for row in rows:
                for pair in zip(row, np.roll(row, -1)):
                    if pair in edges:
                        raise ValueError("Repeated directed edge in polygon mesh.")
                    edges.add(pair)
                triangles.extend((row[0], row[j], row[j+1]) for j in range(1, n-1))
            rows.flags.writeable = False
        if len(np.unique(triangles)) != len(xy):
            raise ValueError("Use every polygon vertex.")
        grid = from_arrays(cells=np.asarray(triangles), coordinates=xy,
                           cell_type="triangle", comm=MPI.COMM_SELF)
        geom = grid.geometry
        self.blocks = {"polygon": (grid, geom.input_global_indices[geom.dofmaps[0]])}
        self.exterior = frozenset(_key(i, j) for i, j in edges if (j, i) not in edges)
        xy.flags.writeable = False
        self.coordinates = xy

    @classmethod
    def from_grid(cls, *, axes, mapping=None, cut=0.25):
        """Clip interior grid corners into diamonds before mapping the vertices."""
        x, y = [np.asarray(a, dtype=float) for a in axes]
        if (not 0 < cut < .5 or any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all()
                                    or np.any(np.diff(a) <= 0) for a in (x, y))):
            raise ValueError("Use increasing axes and 0 < cut < 0.5.")
        m, n = len(x)-1, len(y)-1
        points, cells = {}, []

        def vertex(i, j, di, dj):
            if i in (0, m) or j in (0, n):
                di = dj = 0
            return points.setdefault((i, j, di, dj), len(points))

        for i in range(m):
            for j in range(n):
                ring = []
                for a, b, dx, dy in ((i,j,1,1), (i+1,j,-1,1),
                                     (i+1,j+1,-1,-1), (i,j+1,1,-1)):
                    u, v = vertex(a,b,dx,0), vertex(a,b,0,dy)
                    ring.extend((v,u) if dx == dy else (u,v))
                cells.append(list(dict.fromkeys(ring)))
                if i and j:
                    cells.append([vertex(i,j,*d) for d in ((1,0),(0,1),(-1,0),(0,-1))])
        p = np.array([(x[i]+cut*(x[i+a]-x[i]), y[j]+cut*(y[j+b]-y[j]))
                      for i,j,a,b in points])
        return cls(p if mapping is None else np.asarray(mapping(p.T)).T, cells)


def _check_mapping(cell, xy, local):
    """Screen for inverted quadratic cells at corners and on an interior lattice."""
    import basix

    element = basix.create_element(basix.ElementFamily.P, cell, 2,
                                   basix.LagrangeVariant.equispaced)
    samples = basix.create_lattice(cell, 10, basix.LatticeType.equispaced, True)
    derivatives = element.tabulate(1, samples)[1:3, :, :, 0]
    for start in range(0, len(local), 512):
        points = xy[local[start:start+512]]
        jac = np.einsum("ipk,ckj->cpij", derivatives, points-points[:, :1])
        det = np.linalg.det(jac)
        if not np.isfinite(det).all() or np.any(det <= 0.):
            raise ValueError("Inverted or degenerate quadratic cell geometry.")
