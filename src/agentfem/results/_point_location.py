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
    # Empty points have no links: skip their repeated offsets.
    found = np.diff(hits.offsets) > 0
    if found.any():
        cells[found] = np.minimum.reduceat(hits.array, hits.offsets[:-1][found])
    return cells, None


def evaluate_owned(function, points, cells, reference=None):
    """Evaluate sites already located on this rank, sharing the validated inverse.

    Use direct basis contraction only for scalar or blocked Lagrange fields.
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
    if (reference is not None and V.element.interpolation_ident
            and not V.element.needs_dof_transformations
            and V.dofmap.bs == width and np.prod(function.ufl_shape, dtype=int) == width):
        element = V.element.basix_element
        if element.family == basix.ElementFamily.P and element.value_size == 1:
            data = function.x.array.reshape(-1, width)
            weights = element.tabulate(0, np.ascontiguousarray(reference))[0, :, :, 0]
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

    # The nodal convex hull can both miss and over-admit curved cells.
    # Only a validated inverse decides membership, never tree padding.
    simplex = element.cell_type.name in ("triangle", "tetrahedron")
    cmap, dofs = g.cmaps[0], g.dofmaps[0]
    reference = np.full((len(points), domain.topology.dim), np.nan, dtype=g.x.dtype)
    for row, cell in zip(rows[near], ids[near]):
        if cells[row] < 0 or cell < cells[row]:
            site = _reference_site(cmap, simplex, g.x[dofs[cell]], points[row])
            if site is not None:
                cells[row], reference[row] = cell, site
    return cells, reference
