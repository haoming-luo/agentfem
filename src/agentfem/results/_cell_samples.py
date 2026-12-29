# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit cell-local samples, with no continuous projection across interfaces."""
import numpy as np


def _selection(expression, cells):
    import ufl

    domains = ufl.domain.extract_domains(expression)
    if len(domains) != 1 or ufl.algorithms.extract_arguments(expression):
        raise ValueError("Supply a single-mesh expression without test or trial arguments.")
    from dolfinx.mesh import Mesh
    domain = Mesh(domains[0].ufl_cargo(), domains[0])
    count = domain.topology.index_map(domain.topology.dim).size_local
    if cells is None:
        return domain, np.arange(count, dtype=np.int32)
    ids = np.asarray(cells)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or np.any(ids >= count) or len(np.unique(ids)) != ids.size):
        raise ValueError("Expected distinct owned local cell indices.")
    return domain, ids.astype(np.int32, copy=False)


def sample_quadrature(expression, *, degree, cells=None, flat=False):
    """Physical positions and unsmoothed values at default Basix integration points.

    Arrays share leading (owned cells, points) axes. This is an explicit
    sampling rule, not a claim about the assembly rule or an integration.
    With flat=True combine just those two axes, in the same order for
    positions and values. Vector and tensor components stay intact.
    """
    import ufl
    from ..elements import reference_quadrature

    domain, ids = _selection(expression, cells)
    points, _ = reference_quadrature(domain.basix_cell().name, {"quadrature_degree": degree})
    coords = sample_cell_points(ufl.SpatialCoordinate(domain), reference_points=points, cells=ids)
    values = sample_cell_points(expression, reference_points=points, cells=ids)
    if flat:
        return coords.reshape(-1, coords.shape[-1]), values.reshape(-1, *expression.ufl_shape)
    return coords, values


def sample_cell_points(expression, *, reference_points, cells=None):
    """Evaluate a live UFL quantity at reference coordinates on owned cells.

    Return (cells, points, *value_shape) in the supplied order. This local
    array does not gather across ranks. Caller supplies valid reference points;
    no quadrature rule, weighting or reduction is implied.
    """
    from ..constitutive.quadrature import _cell_expression

    domain, ids = _selection(expression, cells)
    points = np.asarray(reference_points, dtype=domain.geometry.x.dtype)
    if (points.ndim != 2 or points.shape[1] != domain.topology.dim
            or not len(points) or not np.isfinite(points).all()):
        raise ValueError("Expected finite reference points of shape (n, topological dimension).")
    op = _cell_expression(expression, points)
    values = np.asarray(op.eval(domain, ids))
    return values.reshape(len(ids), len(points), *expression.ufl_shape)


def sample_cell_vertices(expression, *, at, cells=None, reduction="unique",
                         expected_cells=None, atol=1.e-10, extrapolate_degree=None):
    """Sample incident cell traces at one physical mesh vertex (serial).

    Default 'unique' refuses ambiguous values. Select a material/side with
    cells, or request 'mean' explicitly for the unweighted corner average.
    'all' returns the incident values in input cell order. Coincident but
    topologically distinct vertices require an explicit cell selection.
    Default evaluates the expression directly. On quads/bricks, explicitly
    request Q1 or Q2 extrapolation from 2 or 3 Gauss sites per axis.
    Recovery precedes the requested intercell reduction.
    """
    import basix
    from dolfinx.mesh import entities_to_geometry

    domain, ids = _selection(expression, cells)
    if domain.comm.size != 1:
        raise NotImplementedError("Vertex trace reduction requires a serial mesh.")
    if reduction not in ("unique", "mean", "all"):
        raise ValueError("Choose unique, mean or all for the vertex traces.")
    if expected_cells is not None and (type(expected_cells) is not int or expected_cells < 1):
        raise ValueError("expected_cells must be a positive integer.")
    x = np.asarray(at, dtype=float)
    dim = domain.geometry.dim
    if (x.shape != (dim,) or not np.isfinite(x).all()
            or not np.isfinite(atol) or atol < 0):
        raise ValueError("Use finite physical coordinates and nonnegative absolute tolerance.")
    top = domain.topology
    corners = basix.geometry(domain.basix_cell())
    top.create_connectivity(top.dim, 0)
    top.create_connectivity(0, top.dim)
    nodes = top.connectivity(top.dim, 0).array.reshape(-1, len(corners))[ids]
    vertices = np.arange(top.index_map(0).size_local, dtype=np.int32)
    geom = entities_to_geometry(domain, 0, vertices, False).ravel()
    match = np.linalg.norm(domain.geometry.x[geom, :dim] - x, axis=1) <= atol
    incident, local = np.nonzero(match[nodes])
    if len(incident) == 0:
        raise ValueError("No selected cell has a vertex at this point.")
    if np.unique(nodes[incident, local]).size != 1:
        raise ValueError("Multiple distinct vertices match; restrict cells or tolerance.")
    if expected_cells is not None and len(incident) != expected_cells:
        raise ValueError(f"Expected {expected_cells} incident cells, found {len(incident)}.")
    if reduction == "unique" and len(incident) != 1:
        raise ValueError("Multiple incident cells: select a side or specify a reduction.")
    if extrapolate_degree is None:
        traces = sample_cell_points(expression, reference_points=corners, cells=ids[incident])
        values = traces[np.arange(len(incident)), local]
    else:
        from ._element_nodes import _gauss_rule
        if type(extrapolate_degree) is not int or extrapolate_degree not in (1, 2):
            raise ValueError("Use extrapolate_degree=1 or 2.")
        sites, _ = basix.make_quadrature(domain.basix_cell(), 2*extrapolate_degree)
        basis, rule = _gauss_rule(domain, extrapolate_degree, sites)
        weights = basis.tabulate(0, corners)[0, :, :, 0] @ rule
        samples = sample_cell_points(expression, reference_points=sites, cells=ids[incident])
        if not np.isfinite(samples).all():
            raise ValueError("Cannot extrapolate nonfinite quadrature values.")
        values = np.einsum("ij,ij...->i...", weights[local], samples)
    if reduction == "all":
        return values
    return values.mean(axis=0) if reduction == "mean" else values[0]
