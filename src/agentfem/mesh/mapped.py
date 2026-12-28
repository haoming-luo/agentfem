# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Tensor-product connectivity and explicit parametric geometry maps."""
from itertools import product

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


def _grid_arrays(axes, mapping, cell_type, degree):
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
    if cell_type not in (tensor_type, simplex_type):
        raise ValueError("cell_type does not match the number of axes.")
    if cell_type == simplex_type and degree != 1:
        raise ValueError("Simplex subdivision currently requires geometry_degree=1.")
    # Axis 0 varies fastest, matching the tensor-product/Basix convention.
    parameters = np.asarray([tuple(reversed(p)) for p in product(*reversed(axes))]).T
    points = parameters if mapping is None else np.asarray(mapping(parameters), dtype=float)
    if (points.ndim != 2 or not dimension <= points.shape[0] <= 3
            or points.shape[1] != parameters.shape[1] or not np.all(np.isfinite(points))):
        raise ValueError("mapping must return finite coordinates for every point, "
                         "with at least as many physical axes as parameter axes (at most 3).")
    sizes = np.asarray([len(axis) for axis in axes], dtype=np.int64)
    strides = np.concatenate(([1], np.cumprod(sizes[:-1])))
    counts = (sizes - 1) // degree
    basis = basix.create_element(basix.ElementFamily.P, getattr(basix.CellType, tensor_type),
                                 degree, basix.LagrangeVariant.equispaced)
    offsets = np.rint(degree * np.asarray(basis.points)).astype(np.int64)
    cells = []
    for reversed_index in product(*(range(int(n)) for n in reversed(counts))):
        base = degree * np.asarray(tuple(reversed(reversed_index)), dtype=np.int64)
        nodes = (base + offsets) @ strides
        if cell_type == tensor_type:
            cells.append(nodes)
        elif dimension == 2:
            a, b, c, d = nodes
            cells.extend(_split_quad(a,b,c,d,"00-11"))
        else:
            a, b, c, d, e, f, g, h = nodes
            cells.extend(((a, b, d, h), (a, d, c, h), (a, c, g, h),
                          (a, g, e, h), (a, e, f, h), (a, f, b, h)))
    return np.asarray(cells, dtype=np.int64), np.ascontiguousarray(points.T)


def mapped_grid(*, axes, mapping=None, cell_type="hexahedron", geometry_degree=1,
                comm=MPI.COMM_WORLD):
    """Map a structured parameter grid into a 2D/3D physical domain.

    ``axes`` specify geometry nodes (degree*cells+1 per axis), not only cell
    corners. ``mapping`` receives (parameter axes, points) and returns
    (physical axes, points); a two-parameter surface can be embedded in 3D.
    The case owns this physical map; this routine owns connectivity, quadratic
    node ordering and MPI distribution. Root rank supplies axes and mapping.
    Supports Q1/Q2 quads/hexes and fixed Q1 triangle/tetrahedron subdivisions.
    The caller remains responsible for a nonfolding physical map; this is not
    a mesh-quality certificate. No crack, material or boundary is inferred.
    """
    return _root_grid(comm, "mapped_grid", cell_type, geometry_degree,
                      lambda: _grid_arrays(axes, mapping, cell_type, geometry_degree))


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


def rectangular_surface(lower, upper, cells, *, diagonal="00-11", comm=MPI.COMM_WORLD):
    """Triangulate an XY rectangle at constant Z, normal +Z.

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
        triangles = triangle_grid_connectivity(shape, diagonal=diagonal)
        x, y = (np.linspace(*bounds[:, i], shape[i]) for i in range(2))
        points = np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x)),
                                  np.full(len(x)*len(y), bounds[0, 2])))
        return triangles, points

    return _root_grid(comm, "rectangular_surface", "triangle", 1, arrays)
