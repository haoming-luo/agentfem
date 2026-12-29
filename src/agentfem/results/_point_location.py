# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Rank-local point location shared by field, history and harmonic probes."""

import numpy as np
from dolfinx import geometry


def locate_owned(domain, points, padding):
    """Return owned cell IDs (-1 outside) and, on curved maps, reference sites."""
    dim = domain.topology.dim
    count = int(domain.topology.index_map(dim).size_local)
    cells = np.full(len(points), -1, dtype=np.int32)
    if not count or not len(points):
        return cells, None
    owned = np.arange(count, dtype=np.int32)
    if len(domain.geometry.cmaps) != 1:
        raise NotImplementedError("Point location requires a single coordinate map.")
    if domain.geometry.cmaps[0].degree > 1:
        return _locate_curved(domain, owned, points, cells, padding)

    tree = geometry.bb_tree(domain, dim, padding=padding, entities=owned)
    candidates = geometry.compute_collisions_points(tree, points)
    hits = geometry.compute_colliding_cells(domain, candidates, points)
    # A trilinear hex face may be warped even at geometry degree one.
    # A bilinear surface in 3D is not the volume inside its four corners.
    kind = domain.topology.cell_type.name
    if kind == "hexahedron" or (kind == "quadrilateral" and domain.geometry.dim == 3):
        if len(hits.array) and not _affine_tensor_cells(domain.geometry, hits.array).all():
            rows = np.repeat(np.arange(len(points)), np.diff(hits.offsets))
            return _validated_candidates(domain, points, cells, rows, hits.array)
    # Empty points have no links: skip their repeated offsets.
    found = np.diff(hits.offsets) > 0
    if found.any():
        cells[found] = np.minimum.reduceat(hits.array, hits.offsets[:-1][found])
    return cells, None


def _affine_tensor_cells(geometry, cells):
    """An affine Q1 map reproduces every vertex from its incident edges at 0."""
    x = geometry.x[geometry.dofmaps[0][cells]]
    edges = x[:, 1:] - x[:, :1]
    # Basix tensor vertices use binary order. Check mixed differences in
    # cell-local coordinates, not against the size of the global translation.
    tol = 32 * np.finfo(x.dtype).eps * np.max(np.abs(edges), axis=1)
    flat = np.all(abs(edges[:, 2] - edges[:, 0] - edges[:, 1]) <= tol, axis=1)
    if x.shape[1] == 8:
        # The opposite face must be the same translation at all four nodes.
        flat &= np.all(abs(edges[:, 4:] - edges[:, :3] - edges[:, 3:4]) <= tol[:, None], axis=(1, 2))
    return flat


def _reference_coordinates(domain, points, cells):
    """Evaluate one coordinate inverse per site when location used straight cells."""
    g = domain.geometry
    result = np.empty((len(cells), domain.topology.dim), dtype=g.x.dtype)
    for row, cell in enumerate(cells):
        x = g.x[g.dofmaps[0][cell]]
        result[row] = g.cmaps[0].pull_back(points[row:row+1] - x[0], x - x[0])[0]
    return result


def prepare_orientation(V):
    """Before selecting the point owner, prepare any edge/face data on all ranks."""
    if V.element.needs_dof_transformations:
        V.mesh.topology.create_entity_permutations()


def _scalar_weights(V, cells, reference):
    """Scalar basis per point, in the same orientation as the stored coefficients."""
    import basix

    element = V.element.basix_element
    if element.value_size != 1 or element.map_type != basix.MapType.identity:
        raise NotImplementedError("Point stencils require an identity-mapped scalar basis.")
    weights = element.tabulate(0, np.ascontiguousarray(reference))[0, :, :, 0]
    if V.element.needs_dof_transformations:
        # Transform the scalar basis, not the interleaved field components.
        permutations = V.mesh.topology.get_cell_permutation_info()
        weights = weights.copy()
        for row, cell in zip(weights, cells, strict=True):
            element.T_apply(row, 1, int(permutations[cell]))
    return weights


def evaluate_owned(function, points, cells, reference=None):
    """Evaluate sites already located on this rank, sharing the validated inverse.

    Use scalar basis contraction for curved Lagrange and oriented block fields.
    Mapped vector elements and specialised spaces keep their own transforms.
    """
    import basix
    from ..elements._composite_tet_dolfinx import is_composite_space, interpolation_weights

    V = function.function_space
    width = V.dofmap.index_map_bs
    if is_composite_space(V):
        values = function.x.array.reshape(-1, width)
        return np.array([
            interpolation_weights(V, int(c), point) @ values[V.dofmap.cell_dofs(c)]
            for point, c in zip(points, cells)
        ])
    if reference is not None and V.mesh.geometry.cmaps[0].degree == 1:
        # A request can mix warped and regular cells. Keep the regular
        # field evaluation identical whether requested alone or in a batch.
        regular = _affine_tensor_cells(V.mesh.geometry, cells)
        if regular.all():
            reference = None
        elif regular.any():
            values = np.empty((len(points), int(np.prod(function.ufl_shape, dtype=int))), dtype=function.x.array.dtype)
            for mask, sites in ((regular, None), (~regular, reference[~regular])):
                part = evaluate_owned(function, points[mask], cells[mask], sites)
                values[mask] = part.reshape((-1, values.shape[1]))
            return values
    oriented = V.element.needs_dof_transformations and width > 1
    if oriented or (reference is not None and V.element.interpolation_ident):
        blocked = V.dofmap.bs == width and np.prod(function.ufl_shape, dtype=int) == width
        if oriented and not blocked:
            raise NotImplementedError("Oriented probes require a complete blocked field.")
        if blocked and (oriented or V.element.basix_element.family == basix.ElementFamily.P):
            if reference is None:
                reference = _reference_coordinates(V.mesh, points, cells)
            data = function.x.array.reshape(-1, width)
            weights = _scalar_weights(V, cells, reference)
            return np.einsum("ij,ijk->ik", weights, data[V.dofmap.list[cells]])
    return np.asarray(function.eval(points, cells))


def _bernstein_transform(element):
    """Map coordinate DOFs to enclosing control points, independent of node order."""
    import basix

    cell, degree = element.cell_type, element.degree
    if degree != 2 or cell.name not in {
        "interval", "triangle", "tetrahedron", "quadrilateral", "hexahedron"
    }:
        raise NotImplementedError(
            f"Unsupported curved point location: {cell.name} of degree {degree}."
        )
    x = basix.create_lattice(cell, degree, basix.LatticeType.equispaced, True)

    def basis(kind, sites):
        return basix.polynomials.tabulate_polynomials(
            basix.PolynomialType.bernstein, kind, degree, np.ascontiguousarray(sites)
        ).T

    if cell.name in ("quadrilateral", "hexahedron"):
        # Basix provides the univariate factors of the tensor-product basis.
        b = np.ones((len(x), 1))
        for axis in range(x.shape[1]):
            v = basis(basix.CellType.interval, x[:, axis:axis + 1])
            b = (b[:, :, None] * v[:, None, :]).reshape(len(x), -1)
    else:
        b = basis(cell, x)
    return np.linalg.solve(b, element.tabulate(0, x)[0, :, :, 0])


def _bounds(g, transform, count):
    """One pass at tree construction; bound temporary storage on large meshes."""
    low = np.empty((count, 3), dtype=g.x.dtype)
    high = np.empty_like(low)
    extra = 0.
    eps = np.finfo(g.x.dtype).eps
    for start in range(0, count, 2048):
        batch = slice(start, min(count, start + 2048))
        nodes = g.x[g.dofmaps[0][batch]]
        # Shift before converting so that the error scales with cell size.
        origin = nodes[:, 0]
        controls = transform @ (nodes - origin[:, None])
        minimum, maximum = nodes.min(axis=1), nodes.max(axis=1)
        margin = eps * (64 * (maximum - minimum) + 8 * np.abs(origin))
        low[batch] = origin + controls.min(axis=1) - margin
        high[batch] = origin + controls.max(axis=1) + margin
        # DOLFINx builds nodal boxes; enlarge them to include the curved image.
        extra = max(extra, (minimum - low[batch]).max(), (high[batch] - maximum).max())
    return low, high, extra


def _reference_site(cmap, simplex, nodes, point):
    x = nodes - nodes[0]
    y = point[None] - nodes[0]
    eps = np.finfo(x.dtype).eps
    try:
        ref = cmap.pull_back(y, x, tol=64 * eps, maxit=30)
    except RuntimeError:
        # A nearby candidate box need not admit a convergent inverse.
        return None

    # Rounding world coordinates far from the origin may put a boundary
    # root just outside. Test the image of a point IN the reference cell,
    # and never use a remote root (DOLFINx evaluates to 1.e-6 by default).
    bounded = np.clip(ref, 0., 1.)
    if simplex:
        bounded /= max(1., bounded.sum())
    if not np.all(np.abs(ref - bounded) <= 1.e-6):
        return None
    # In particular, a normal projection onto an embedded cell is not a hit.
    residual = cmap.push_forward(bounded, x) - y
    tolerance = eps * (128 * np.ptp(x, axis=0) + 8 * np.abs(nodes[0]))
    return bounded[0] if np.all(np.abs(residual) <= tolerance) else None


def _locate_curved(domain, owned, points, cells, padding):
    from ..mesh.quality import _basix_coordinate_element

    g = domain.geometry
    element = _basix_coordinate_element(domain)
    transform = _bernstein_transform(element)
    low, high, extra = _bounds(g, transform, len(owned))
    tree = geometry.bb_tree(domain, domain.topology.dim,
                            padding=max(padding, extra), entities=owned)
    candidates = geometry.compute_collisions_points(tree, points)
    ids = candidates.array
    rows = np.repeat(np.arange(len(points)), np.diff(candidates.offsets))
    near = ((points[rows] >= low[ids]) & (points[rows] <= high[ids])).all(axis=1)

    return _validated_candidates(domain, points, cells, rows[near], ids[near],
                                 simplex=element.cell_type.name in ("triangle", "tetrahedron"))


def _validated_candidates(domain, points, cells, rows, ids, *, simplex=False):
    """Reject projections onto a face or an extension of the coordinate map."""
    g = domain.geometry
    cmap, dofs = g.cmaps[0], g.dofmaps[0]
    reference = np.full((len(points), domain.topology.dim), np.nan, dtype=g.x.dtype)
    for row, cell in zip(rows, ids, strict=True):
        if cells[row] < 0 or cell < cells[row]:
            site = _reference_site(cmap, simplex, g.x[dofs[cell]], points[row])
            if site is not None:
                cells[row], reference[row] = cell, site
    return cells, reference
