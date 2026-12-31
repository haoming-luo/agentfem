# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Tensor-product connectivity and explicit parametric geometry maps."""
from math import prod

import basix
import numpy as np
from mpi4py import MPI


def _split_quad(a, b, c, d, diagonal):
    if diagonal == "00-11":
        return ((a,b,d), (a,d,c))
    if diagonal == "10-01":
        return ((a,b,c), (c,b,d))
    raise ValueError("Choose the grid diagonal '00-11' or '10-01'.")


def triangle_grid_connectivity(shape, *, diagonal="00-11"):
    """Connect a structured vertex array [i,j] in its NumPy (C) order.

    Vertices need not be evenly spaced or coplanar. Cells are oriented from
    increasing i toward increasing j. The diagonal joins opposite corners of
    each quad, e.g. 10-01 joins [i+1,j] and [i,j+1]. Coordinates stay with
    the project; pass the resulting indices and vertices to mesh.from_arrays.
    For alternating diagonals choose 'alternate_i' or 'alternate_j'; the
    first strip uses 00-11 and the next uses 10-01 along the named index.
    """
    shape = tuple(shape)
    if len(shape) != 2 or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v < 2 for v in shape):
        raise ValueError("Expected two grid vertex counts of at least two.")
    indices = np.arange(int(shape[0])*int(shape[1]), dtype=np.int64).reshape(shape)
    corners = (indices[:-1,:-1],indices[1:,:-1],indices[:-1,1:],indices[1:,1:])
    if diagonal in ("alternate_i", "alternate_j"):
        i, j = np.ogrid[:shape[0]-1, :shape[1]-1]
        alternate = (i if diagonal == "alternate_i" else j) % 2
        triangles = tuple(tuple(np.where(alternate, b, a) for a,b in zip(ta,tb))
                          for ta,tb in zip(_split_quad(*corners,"00-11"),
                                           _split_quad(*corners,"10-01")))
    else:
        triangles = _split_quad(*corners, diagonal)
    return np.stack([np.stack(t,axis=-1) for t in triangles],axis=-2).reshape(-1,3)


def _close_seam(cells, points, sizes, axis):
    """Identify two coincident end traces; axis 0 varies fastest."""
    # Every (inner,outer) pair is one parameter line along the seam axis.
    inner = int(np.prod(sizes[:axis], dtype=np.int64))
    lines = points.reshape(-1, sizes[axis], inner, points.shape[1])
    extent = np.ptp(lines, axis=1).max(axis=-1)
    tolerance = 64*np.finfo(float).eps*extent
    if np.any(np.max(abs(lines[:, 0] - lines[:, -1]), axis=-1) > tolerance):
        raise ValueError("The mapped endpoints along periodic_axis must coincide.")
    if np.any(np.max(abs(np.diff(lines, axis=1)), axis=-1) <= tolerance[:,None,:]):
        raise ValueError("A periodic_axis edge has zero length.")
    unique = np.ascontiguousarray(lines[:, :-1].reshape(-1, points.shape[1]))
    indices = np.arange(len(unique), dtype=np.int64).reshape(-1, sizes[axis]-1, inner)
    remap = np.concatenate((indices, indices[:, :1]), axis=1).ravel()
    return remap[cells], unique


def _tensor_points(axes):
    """Cartesian product, axis 0 fastest, without a Python tuple per node."""
    shape = tuple(len(axis) for axis in reversed(axes))
    points = np.empty((prod(shape), len(axes)), dtype=float)
    grid = points.reshape(*shape, len(axes))
    for i, axis in enumerate(axes):
        grid[..., i] = axis.reshape(-1, *([1] * i))
    return points.T


def _cell_mask(axes, degree, include):
    corners = [axis[::degree] for axis in axes]
    centers = _tensor_points([0.5 * a[:-1] + 0.5 * a[1:] for a in corners])
    selection = include(centers)
    if np.ma.is_masked(selection):
        raise ValueError("include must decide every parent cell; masked values are not allowed.")
    mask = np.asarray(selection)
    if mask.dtype.kind != "b" or mask.shape != (centers.shape[1],):
        raise ValueError("include must return one boolean per parent cell.")
    if not mask.any():
        raise ValueError("include selected no cells.")
    return mask


def _crossed_quads(quads, parameters, order):
    """Split retained Basix Q1 cells around their parameter-space centres."""
    centers = (parameters[:, quads[:, 0]] + parameters[:, quads[:, 3]]) * .5
    if order == "edge":
        first, second = quads[:, [0, 0, 2, 1]], quads[:, [1, 2, 3, 3]]
    else:
        first = quads[:, [0, 1, 3, 2]]
        second = np.roll(first, -1, axis=1)
    mid = np.broadcast_to(parameters.shape[1] + np.arange(len(quads))[:, None], first.shape)
    triangles = np.stack([first, second, mid], axis=-1)
    return triangles.reshape(-1, 3), np.hstack([parameters, centers])


def _grid_arrays(axes, mapping, cell_type, degree, diagonal, include=None,
                 triangle_order="oriented", periodic_axis=None):
    axes = tuple(np.asarray(axis, dtype=float) for axis in axes)
    dimension = len(axes)
    if dimension not in (2, 3):
        raise ValueError("mapped_grid requires two or three coordinate axes.")
    if isinstance(degree, bool) or degree not in (1, 2):
        raise ValueError("geometry_degree must be 1 or 2.")
    degree = int(degree)
    for axis in axes:
        if (axis.ndim != 1 or axis.size < degree + 1
                or not np.all(np.isfinite(axis))
                or (axis.size - 1) % degree
                or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))):
            raise ValueError("Axes must be finite, strictly monotone and contain degree*cells+1 nodes.")
    tensor_type = "quadrilateral" if dimension == 2 else "hexahedron"
    simplex_type = "triangle" if dimension == 2 else "tetrahedron"
    prism = dimension == 3 and cell_type == "prism"
    if prism and degree != 1:
        raise ValueError("Prism subdivision requires geometry_degree=1.")
    if not prism and cell_type not in (tensor_type, simplex_type):
        raise ValueError("cell_type does not match the number of axes.")
    if cell_type == simplex_type and degree != 1:
        raise ValueError("Simplex subdivision currently requires geometry_degree=1.")
    if periodic_axis is not None:
        if (isinstance(periodic_axis, bool) or not isinstance(periodic_axis, (int, np.integer))
                or not 0 <= periodic_axis < dimension):
            raise ValueError("periodic_axis must be a single zero-based parameter axis.")
        if degree != 1 or cell_type not in ("triangle", "quadrilateral", "hexahedron"):
            raise ValueError("periodic_axis requires a linear triangle, quadrilateral or hexahedron.")
        if len(axes[periodic_axis]) < 4:
            raise ValueError("periodic_axis requires at least three intervals.")
        if include is not None or diagonal == "crossed":
            raise ValueError("periodic_axis requires a full grid without crossed centres.")
    crossed = cell_type == "triangle" and diagonal == "crossed"
    if triangle_order != "oriented" and not (crossed and triangle_order == "edge"):
        raise ValueError("Use 'oriented' triangle order, or 'edge' for crossed planar triangles.")
    sizes = np.asarray([len(axis) for axis in axes], dtype=np.int64)
    mask = _cell_mask(axes, degree, include) if include is not None else None
    if cell_type == "triangle" and not crossed:
        # Convert the C order of the triangle helper to axis-0-fastest.
        triangles = triangle_grid_connectivity(sizes, diagonal=diagonal)
        triangles = triangles.reshape(sizes[0]-1, sizes[1]-1, 2, 3).swapaxes(0, 1).reshape(-1, 2, 3)
        if mask is not None:
            triangles = triangles[mask]
        cells = (triangles % sizes[1]*sizes[0] + triangles // sizes[1]).reshape(-1, 3)
    else:
        if diagonal != "00-11" and not crossed:
            raise ValueError("Diagonal selection is only available for triangles.")
        strides = np.concatenate(([1], np.cumprod(sizes[:-1])))
        counts = (sizes - 1) // degree
        basis = basix.create_element(basix.ElementFamily.P, getattr(basix.CellType, tensor_type),
                                     degree, basix.LagrangeVariant.equispaced)
        offsets = np.rint(degree * np.asarray(basis.points)).astype(np.int64) @ strides
        if cell_type == "tetrahedron":
            # Six tetrahedra sharing the 000-111 body diagonal.
            offsets = offsets[[[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                               [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]].ravel()
        elif prism:
            offsets = offsets[[[0, 1, 3, 4, 5, 7], [0, 3, 2, 4, 7, 6]]].ravel()
        base = np.zeros(tuple(reversed(counts)), dtype=np.int64)
        for i, (n, stride) in enumerate(zip(counts, strides)):
            base += (np.arange(n) * degree * stride).reshape(-1, *([1] * i))
        origins = base.ravel() if mask is None else base.ravel()[mask]
        cells = origins[:, None] + offsets
        if cell_type == "tetrahedron":
            cells = cells.reshape(-1, 4)
        elif prism:
            cells = cells.reshape(-1, 6)

    parameters = _tensor_points(axes)
    if mask is not None and not mask.all():
        # Compact by original node number, never by coordinate coincidence.
        used = np.zeros(parameters.shape[1], dtype=bool)
        used[cells] = True
        parameters = parameters[:, used]
        cells = used.cumsum(dtype=np.int64)[cells] - 1
    if crossed:
        cells, parameters = _crossed_quads(cells, parameters, triangle_order)
    points = parameters if mapping is None else np.asarray(mapping(parameters), dtype=float)
    if (points.ndim != 2 or not dimension <= points.shape[0] <= 3
            or points.shape[1] != parameters.shape[1] or not np.all(np.isfinite(points))):
        raise ValueError("mapping must return finite coordinates for every point, "
                         "with at least as many physical axes as parameter axes (at most 3).")
    if triangle_order == "edge" and points.shape[0] != 2:
        raise ValueError("Edge order has mixed orientation; use oriented triangles for surfaces.")
    coordinates = np.ascontiguousarray(points.T)
    if periodic_axis is not None:
        return _close_seam(cells, coordinates, sizes, periodic_axis)
    return cells, coordinates


def mapped_grid_arrays(*, axes, mapping=None, cell_type="hexahedron", geometry_degree=1,
                       diagonal="00-11", include=None, triangle_order="oriented", periodic_axis=None):
    """Return (coordinates, cells) in serial input order, before mesh distribution.

    Options match :func:`mapped_grid`. Use when an element array or node set
    needs the original indices. Pass the arrays to :func:`from_arrays` with the
    same cell type and degree. Input node numbers are not field DOF numbers.
    """
    cells, points = _grid_arrays(axes, mapping, cell_type, geometry_degree, diagonal,
                                 include, triangle_order, periodic_axis)
    return points, np.ascontiguousarray(cells)


def mapped_grid(*, axes, mapping=None, cell_type="hexahedron", geometry_degree=1,
                diagonal="00-11", include=None, triangle_order="oriented", periodic_axis=None, comm=MPI.COMM_WORLD):
    """Map a structured parameter grid into a 2D/3D physical domain.

    ``axes`` specify geometry nodes (degree*cells+1 per axis), not only cell
    corners. ``mapping`` receives (parameter axes, points) and returns
    (physical axes, points); a two-parameter surface can be embedded in 3D.
    The case owns this physical map; this routine owns connectivity, quadratic
    node ordering and MPI distribution. Root rank supplies axes and mapping.
    Supports Q1/Q2 quads/hexes and linear triangle/tetrahedron/prism subdivisions.
    Optional include(x) returns a Boolean per tensor cell at its corner
    midpoint in parameter space, before subdivision and mapping. Use it for
    grid-aligned openings or stepped sections. Only nodes of retained cells
    reach mapping. Place exact feature boundaries on cell edges.
    For triangles choose a diagonal as in triangle_grid_connectivity;
    alternate_i alternates along axes[0], alternate_j along axes[1].
    With diagonal="crossed", append a centre per retained rectangle (axis 0
    fastest) and map it together with the corners. Four consistently oriented
    triangles surround each centre. For planar data exchange only, set
    triangle_order="edge" to order edges bottom, left, top, right with
    increasing parameter indices and the centre last in each triangle.
    This gives mixed orientation; do not use it for oriented normals.
    Set periodic_axis to a zero-based parameter direction to close one seam
    on linear triangles, quads or hexes. Supply both endpoints (at least
    three intervals); their physical images must coincide pointwise. Omit
    the final station when indexing input nodes, with axis 0 fastest.
    This merges nodes; it does not constrain spatially separated faces.
    This needs a full grid (no include or crossed centres).
    The caller remains responsible for a nonfolding physical map; this is not
    a mesh-quality certificate. No crack, material or boundary is inferred.
    """
    return _root_grid(comm, "mapped_grid", cell_type, geometry_degree,
                      lambda: _grid_arrays(axes, mapping, cell_type, geometry_degree,
                                           diagonal, include, triangle_order, periodic_axis))


def quarter_cylinder_grid(*, core_width, sectors, radii, heights,
                          geometry_degree=1, comm=MPI.COMM_WORLD):
    """Solid first-quadrant cylinder with a square core and concentric hexahedra.

    Radii and heights are corner stations, not midsides. An even number of
    sectors connects the two outer core edges to the first circle. For Q2
    geometry, angular midsides lie on the circles. No symmetries are imposed.
    """
    def arrays():
        p = geometry_degree
        r, z = (np.asarray(a, dtype=float) for a in (radii, heights))
        if (p not in (1,2) or type(p) is not int or not isinstance(sectors, (int,np.integer))
                or sectors < 2 or sectors % 2 or not np.isfinite(core_width) or core_width <= 0.
                or any(a.ndim != 1 or not np.isfinite(a).all() or np.any(np.diff(a)<=0)
                       for a in (r,z)) or not len(r) or len(z)<2 or r[0]<=np.sqrt(2)*core_width):
            raise ValueError("Use positive core, increasing radii outside the core, even sectors, "
                             "increasing heights and geometry degree 1 or 2.")
        def stations(x):
            return x if p==1 else np.sort(np.r_[x,(x[1:]+x[:-1])/2])
        width = sectors*p//2
        axis = np.linspace(0.,core_width,width+1)
        xy = [(x,y) for y in axis for x in axis]
        square = np.arange(len(xy)).reshape(width+1,width+1)
        rim = np.r_[square[:,-1],square[-1,-2::-1]]
        rows = [rim]
        theta = np.linspace(0.,np.pi/2,sectors*p+1)
        circle = np.column_stack((np.cos(theta),np.sin(theta)))
        if p==2:
            chord = r[0]*circle
            chord[1::2] = .5*(chord[:-1:2]+chord[2::2])
            rows.append(np.arange(len(xy), len(xy)+len(theta)))
            xy.extend(.5*(chord + np.asarray(xy)[rim]))
        for radius in stations(r):
            rows.append(np.arange(len(xy), len(xy)+len(theta)))
            xy.extend(radius*circle)
        levels = stations(z)
        xyz = np.column_stack((np.tile(xy,(len(levels),1)),np.repeat(levels,len(xy))))
        local = basix.create_element(basix.ElementFamily.P,basix.CellType.hexahedron,
                                     p,basix.LagrangeVariant.equispaced)
        i,j,k = np.rint(p*local.points).astype(int).T
        # The ring block's row index is radial; its column index is angular.
        base = [square[b+j,a+i] for b in range(0,width,p) for a in range(0,width,p)]
        rings = np.asarray(rows)
        base.extend(rings[b+i,a+j] for b in range(0,len(rows)-1,p)
                    for a in range(0,len(theta)-1,p))
        cells = np.vstack([np.asarray(base) + (l+k)*len(xy) for l in range(0,len(levels)-1,p)])
        return cells, xyz

    return _root_grid(comm,"quarter_cylinder_grid","hexahedron",geometry_degree,arrays)


def split_rectangle(*, x_bounds, y_stations, start, end, fractions, comm=MPI.COMM_WORLD):
    """Two conforming Q1 blocks with duplicate nodes inside a straight slit.

    Supply increasing Y stations including both tips. The slit extends from
    start to end in increasing Y; outside that interval the shared interface
    continues vertically. Fractions span each row from interface to side.
    """
    def arrays():
        y, f, bounds, tips = (np.asarray(v, dtype=float)
                              for v in (y_stations, fractions, x_bounds, [start,end]))
        if (bounds.shape != (2,) or tips.shape != (2,2)
                or any(a.ndim!=1 or len(a)<2 or np.any(np.diff(a)<=0) for a in (y,f))
                or not all(np.isfinite(a).all() for a in (y,f,bounds,tips))
                or f[0]!=0 or f[-1]!=1 or np.any(tips[:,0]<=bounds[0])
                or np.any(tips[:,0]>=bounds[1]) or not y[0]<tips[0,1]<tips[1,1]<y[-1]
                or not np.isin(tips[:,1],y).all()
                or np.count_nonzero((tips[0,1]<y)&(y<tips[1,1]))<1):
            raise ValueError("Use ordered axes and fractions [0,1] with both slit tips and interior nodes.")
        mid = np.interp(y,tips[:,1],tips[:,0])
        points, cells = [], []
        left = np.empty(len(y), dtype=int)
        for side, edge in enumerate(bounds):
            ids = np.empty((len(y),len(f)),dtype=int)
            for j, level in enumerate(y):
                shared = side and not tips[0,1]<level<tips[1,1]
                if shared:
                    ids[j,0] = left[j]
                start_index = int(shared)
                xs = mid[j] + f[start_index:]*(edge-mid[j])
                ids[j,start_index:] = np.arange(len(points),len(points)+len(xs))
                points.extend((x,level) for x in xs)
            if not side:
                left[:] = ids[:,0]
                ids = ids[:,::-1]
            cells.extend(np.column_stack([a.ravel() for a in (
                ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]))
        return np.asarray(cells),np.asarray(points)

    return _root_grid(comm,"split_rectangle","quadrilateral",1,arrays)


def _root_grid(comm, label, cell_type, geometry_degree, arrays):
    """Propagate geometry errors collectively before entering from_arrays."""
    from . import from_arrays

    error = None
    topology = coordinates = None
    if comm.rank == 0:
        try:
            topology, coordinates = arrays()
            descriptor = (str(cell_type), int(geometry_degree), coordinates.shape[1],
                          topology.shape[1])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise ValueError(f"{label}: {error}")
    selected_type, degree, dimension, width = comm.bcast(
        descriptor if comm.rank == 0 else None, root=0)
    if comm.rank != 0:
        topology = np.empty((0, width), dtype=np.int64)
        coordinates = np.empty((0, dimension), dtype=float)
    return from_arrays(cells=topology, coordinates=coordinates,
                       cell_type=selected_type, geometry_degree=degree, comm=comm)


def polyline(coordinates, *, comm=MPI.COMM_WORLD):
    """Connect consecutive XY or XYZ stations with straight interval cells.

    Rank zero supplies one row per station. Preserve the given path and all
    bends, without sorting, resampling or welding coincident endpoints.
    Use from_arrays for branches or a topologically closed path. Local mesh
    numbering after distribution need not match the input station order.
    """
    def arrays():
        points = np.asarray(coordinates)
        if (points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) < 2
                or points.dtype.kind not in "iuf" or not np.isfinite(points).all()):
            raise ValueError("Supply at least two finite XY or XYZ stations.")
        points = np.asarray(points, dtype=float)
        if np.any(np.all(points[1:] == points[:-1], axis=1)):
            raise ValueError("Consecutive stations would make a zero-length cell.")
        nodes = np.arange(len(points), dtype=np.int64)
        return np.column_stack((nodes[:-1], nodes[1:])), points

    return _root_grid(comm, "polyline", "interval", 1, arrays)


def rectangular_surface(lower, upper, cells, *, diagonal="00-11", cell_type="triangle", comm=MPI.COMM_WORLD):
    """Mesh an XY rectangle at constant Z, normal +Z.

    Use cell_type="quadrilateral" for Q1 quads, or diagonal="crossed"
    for four triangles sharing a new centre vertex in each rectangle.

    Supply opposite XYZ corners and rectangle counts on rank zero.
    Vertex and cell order follow triangle_grid_connectivity.
    """
    def arrays():
        bounds = np.asarray([lower, upper], dtype=float)
        if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                or bounds[0, 2] != bounds[1, 2]
                or not np.all(bounds[1, :2] > bounds[0, :2])):
            raise ValueError("Use increasing X,Y corners with one common Z.")
        counts = tuple(cells)
        if len(counts) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
                                   or n <= 0 for n in counts):
            raise ValueError("Expected two positive integer cell counts.")
        shape = tuple(int(n) + 1 for n in counts)
        x, y = (np.linspace(*bounds[:, i], shape[i]) for i in range(2))
        points = np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x)),
                                  np.full(len(x)*len(y), bounds[0, 2])))
        if cell_type not in ("triangle", "quadrilateral"):
            raise ValueError("Expected triangle or quadrilateral.")
        if cell_type == "quadrilateral" or diagonal == "crossed":
            ids = np.arange(len(points)).reshape(shape)
            a = ids[:-1, :-1].ravel()
            quads = a[:, None] + [0, len(y), 1, len(y)+1]
            if cell_type == "quadrilateral":
                if diagonal != "00-11":
                    raise ValueError("Cannot split quadrilateral cells along a diagonal.")
                return quads, points
            triangles, vertices = _crossed_quads(quads, points.T, "oriented")
            return triangles, np.ascontiguousarray(vertices.T)
        return triangle_grid_connectivity(shape, diagonal=diagonal), points

    return _root_grid(comm, "rectangular_surface", cell_type, 1, arrays)


def spherical_patches(*, center, radius, directions, faces, divisions, comm=MPI.COMM_WORLD):
    """Mesh spherical Q1 panels defined by cyclic corner indices into 3D rays.

    Each edge follows the shorter great-circle arc. Coons interpolation
    followed by radial projection fills the panel. Use shared corner indices
    and opposite edge traversal to join panels, not a coordinate tolerance.
    """
    def arrays():
        origin, rays = np.asarray(center, float), np.asarray(directions, float)
        panels = np.asarray(faces)
        n = divisions
        if (origin.shape != (3,) or not np.isfinite(origin).all()
                or not np.isfinite(radius) or radius <= 0 or rays.ndim != 2
                or rays.shape[1] != 3 or not np.isfinite(rays).all()
                or not np.all(np.linalg.norm(rays, axis=1) > 0)):
            raise ValueError("Supply a finite centre, positive radius and nonzero XYZ rays.")
        if (panels.ndim != 2 or panels.shape[1] != 4 or not len(panels)
                or panels.dtype.kind not in "iu" or panels.min() < 0 or panels.max() >= len(rays)
                or not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1):
            raise ValueError("Use cyclic quads of valid ray indices and a positive subdivision count.")
        rays = rays / np.linalg.norm(rays, axis=1)[:, None]

        def arc(a, b, t):
            angle = np.arccos(np.clip(a @ b, -1., 1.))
            if np.sin(angle) < 1.e-12:
                raise ValueError("Coincident or antipodal arc endpoints.")
            return (np.sin((1-t)*angle)*a + np.sin(t*angle)*b) / np.sin(angle)

        edges, seen, points, cells = set(), {}, [], []
        u, v = np.mgrid[0:n+1, 0:n+1][..., None] / n
        for face in panels:
            if len(set(face)) != 4:
                raise ValueError("Repeated corner in panel.")
            for pair in zip(face, np.roll(face, -1)):
                if pair in edges:
                    raise ValueError("Shared edges require opposite traversal.")
                edges.add(pair)
            a, b, c, d = rays[face]
            q = ((1-v)*arc(a, b, u) + v*arc(d, c, u) + (1-u)*arc(a, d, v) + u*arc(b, c, v)
                 - (1-v)*((1-u)*a+u*b) - v*((1-u)*d+u*c))
            length = np.linalg.norm(q, axis=2)
            if np.any(length < 1.e-12):
                raise ValueError("Singular panel projection.")
            xyz = origin + radius*q / length[..., None]
            ids = np.empty((n+1, n+1), dtype=np.int64)
            for i, j in np.ndindex(ids.shape):
                # Integer edge weights identify the same station on either side.
                weights = ((n-i)*(n-j), i*(n-j), i*j, (n-i)*j)
                key = tuple(sorted((k, w) for k, w in zip(face, weights) if w))
                if key not in seen:
                    seen[key] = len(points)
                    points.append(xyz[i,j])
                ids[i,j] = seen[key]
            cells.extend(np.stack([ids[:-1,:-1], ids[1:,:-1], ids[:-1,1:], ids[1:,1:]],
                                  axis=-1).reshape(-1, 4))
        return np.asarray(cells), np.asarray(points)

    return _root_grid(comm, "spherical_patches", "quadrilateral", 1, arrays)
