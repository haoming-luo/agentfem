# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit cell-local samples, with no continuous projection across interfaces."""
from collections.abc import Mapping

import numpy as np
import ufl

from .._observations import _require_unmasked
from .core import _finite_array


def _domain(expression):
    from dolfinx.mesh import Mesh

    domains = ufl.domain.extract_domains(expression)
    if len(domains) != 1:
        raise ValueError("Supply a single-mesh expression without test or trial arguments.")
    return Mesh(domains[0].ufl_cargo(), domains[0])


def _owned_cells(domain, cells):
    count = domain.topology.index_map(domain.topology.dim).size_local
    if cells is None:
        return np.arange(count, dtype=np.int32)
    _require_unmasked(cells, label="selected cell indices")
    if isinstance(cells, (tuple, list)):
        if not cells:
            return np.empty(0, dtype=np.int32)
        if any(isinstance(i, (bool, np.bool_)) for i in cells):
            raise ValueError("Use integer cell indices, not booleans.")
    ids = np.asarray(cells)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or np.any(ids >= count) or len(np.unique(ids)) != ids.size):
        raise ValueError("Expected distinct owned local cell indices.")
    return ids.astype(np.int32, copy=False)


def _evaluate(expression, domain, points, ids):
    from ..assembly import _cell_expression

    values = _cell_expression(expression, points).eval(domain, ids)
    return np.asarray(values).reshape(len(ids), len(points), *expression.ufl_shape)


def _sample(expression, cells, sites, *, physical=False, flat=False):
    """Select once. Keep each expression separate so installed kernels are reusable."""
    grouped = isinstance(expression, Mapping)
    items = tuple(expression.items()) if grouped else ((None, expression),)
    if not items:
        raise ValueError("Supply at least one cell expression.")
    domain = _domain(items[0][1])
    comm = domain.comm

    def prepare():
        for key, expr in items:
            if grouped and (not isinstance(key, str) or not key):
                raise ValueError("Use nonempty string field names.")
            if (ufl.domain.extract_domains(expr) != (domain.ufl_domain(),)
                    or ufl.algorithms.extract_arguments(expr)):
                raise ValueError("Supply expressions on the same mesh without test or trial arguments.")
        ids = _owned_cells(domain, cells)
        raw = sites(domain)
        points = _finite_array(raw, label="reference points", dtype=domain.geometry.x.dtype)
        if points.ndim != 2 or points.shape[1] != domain.topology.dim or not len(points):
            raise ValueError("Expected finite reference points of shape (n, topological dimension).")
        return ids, points

    if comm.size > 1:
        from .. import _mpi_collectives
        from ..backends._compiled_forms import expression_key
        from ..provenance import collective_call

        def plan():
            ids, points = prepare()
            keys = tuple((name, expression_key(expr, points)) for name, expr in items)
            return ids, points, (physical, flat, keys)

        ids, points, layout = collective_call(plan, comm=comm, label="Cell sampling")
        if any(other != layout for other in _mpi_collectives.object_allgather(comm, layout)):
            raise ValueError("Cell expressions, names, order and reference sites must agree on every rank.")
    else:
        ids, points = prepare()

    def evaluate(expr):
        values = _evaluate(expr, domain, points, ids)
        return values.reshape(-1, *expr.ufl_shape) if flat else values

    coords = evaluate(ufl.SpatialCoordinate(domain)) if physical else None
    fields = {name: evaluate(expr) for name, expr in items} if grouped else evaluate(expression)
    return (coords, fields) if physical else fields


def sample_quadrature(expression, *, degree, cells=None, flat=False):
    """Physical positions and raw cell values at default Basix integration points.

    For a mapping of names to expressions on one mesh, return one position
    array and a mapping of values in the same order. Arrays share leading
    (owned cells, points) axes. With flat=True combine just those axes,
    preserving vector and tensor components. This is a sampling rule,
    not a claim about assembly, weighting or continuous projection.

    Use the same fields on all ranks. MPI checks the expression structure,
    not which of two same-space coefficients a name denotes.
    """
    from ..elements import reference_quadrature

    def sites(domain):
        return reference_quadrature(domain.basix_cell().name, {"quadrature_degree": degree})[0]

    return _sample(expression, cells, sites, physical=True, flat=flat)


def sample_cell_points(expression, *, reference_points, cells=None):
    """Evaluate one expression or a named mapping at reference cell coordinates.

    Each array has shape (cells, points, *value_shape). Under MPI call on
    every rank with the same expressions and sites; cells are local and
    results are not gathered. No weighting or reduction is implied.
    """
    return _sample(expression, cells, lambda domain: reference_points)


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

    domain = _domain(expression)
    if ufl.algorithms.extract_arguments(expression):
        raise ValueError("Supply a single-mesh expression without test or trial arguments.")
    ids = _owned_cells(domain, cells)
    if domain.comm.size != 1:
        raise NotImplementedError("Vertex trace reduction requires a serial mesh.")
    if reduction not in ("unique", "mean", "all"):
        raise ValueError("Choose unique, mean or all for the vertex traces.")
    if expected_cells is not None and (type(expected_cells) is not int or expected_cells < 1):
        raise ValueError("expected_cells must be a positive integer.")
    x = _finite_array(at, label="vertex coordinates")
    dim = domain.geometry.dim
    if x.shape != (dim,) or not np.isfinite(atol) or atol < 0:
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
        traces = _evaluate(expression, domain, corners, ids[incident])
        values = traces[np.arange(len(incident)), local]
    else:
        from ._element_nodes import _gauss_rule
        if type(extrapolate_degree) is not int or extrapolate_degree not in (1, 2):
            raise ValueError("Use extrapolate_degree=1 or 2.")
        sites, _ = basix.make_quadrature(domain.basix_cell(), 2*extrapolate_degree)
        basis, rule = _gauss_rule(domain, extrapolate_degree, sites)
        weights = basis.tabulate(0, corners)[0, :, :, 0] @ rule
        samples = _evaluate(expression, domain, sites, ids[incident])
        if not np.isfinite(samples).all():
            raise ValueError("Cannot extrapolate nonfinite quadrature values.")
        values = np.einsum("ij,ij...->i...", weights[local], samples)
    if reduction == "all":
        return values
    return values.mean(axis=0) if reduction == "mean" else values[0]
