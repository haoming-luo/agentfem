# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Symmetric multipoint finite-volume diffusion on affine TRI3 or TET4.

Each cell has one unknown and every (face, vertex) a distinct local trace.
The traces are eliminated in vertex stars; no orthogonal-grid approximation.
The supplied source is div(K grad T); positive flux is outward heat flow.
See Cast3M vfsym2/4.eso (2D), sym2d3/sym4d3.eso (3D). The simplex
form below uses barycentric gradients instead of coordinate cross products.
"""

from math import factorial

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ._multipoint import _balance
from ._common import _real, _tensor


def _geometry(points, cells):
    dim = points.shape[-1] if points.ndim == 2 else 0
    if dim not in (2, 3) or cells.ndim != 2 or cells.shape[1] != dim + 1:
        raise ValueError("Only affine TRI3 or TET4 in their own dimension are supported.")
    if cells.dtype.kind not in "iu" or not cells.size or cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("Invalid simplex connectivity.")
    x = points[cells]
    edges = x[:, 1:] - x[:, :1]
    volumes = np.abs(np.linalg.det(edges)) / factorial(dim)
    scale = np.linalg.norm(edges, axis=2).max(axis=1)
    if np.any(volumes <= 32 * np.finfo(float).eps * scale**dim):
        raise ValueError("Degenerate simplex.")
    dual = np.linalg.inv(edges).transpose(0, 2, 1)
    gradients = np.concatenate((-dual.sum(axis=1, keepdims=True), dual), axis=1)
    others = np.array([np.delete(np.arange(dim + 1), i) for i in range(dim + 1)])
    # Face j is opposite local vertex j. Its gradient points into the cell.
    facets = np.sort(cells[:, others], axis=2).reshape(-1, dim)
    faces, first, ids, count = np.unique(
        facets, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    ids = ids.reshape(cells.shape)
    if np.any(count > 2):
        raise ValueError("Non-manifold simplex face.")
    norm = np.linalg.norm(gradients, axis=2)
    normals = -gradients / norm[:, :, None]
    shared = count == 2
    closure = np.zeros((len(faces), dim))
    np.add.at(closure, ids, normals)
    if np.any(np.linalg.norm(closure[shared], axis=1) > 1.0e-9):
        raise ValueError("Overlapping cells at a shared face.")
    areas = (dim * volumes[:, None] * norm).ravel()[first]
    return (
        x.mean(axis=1),
        volumes,
        gradients,
        others,
        faces,
        ids,
        areas,
        normals.reshape(-1, dim)[first],
        ~shared,
    )


def _conditions(points, faces, areas, normals, exterior, boundary):
    dim = points.shape[1]
    xb = points[faces[exterior]]
    normal = normals[exterior]
    kind, data = boundary(xb.mean(axis=1), normal)
    kind = np.broadcast_to(kind, (len(xb),))
    if not np.isin(kind, ("temperature", "flux")).all():
        raise ValueError("Set each exterior face to temperature or flux.")
    temperature = np.zeros(len(faces), dtype=bool)
    temperature[exterior] = kind == "temperature"
    values = np.zeros(len(faces))
    values[exterior] = _real(data)
    heat = np.where(temperature, 0.0, values * areas / dim)
    trace = np.zeros(faces.shape)
    if dim == 2:
        # PENT receives endpoint temperatures. Each near-vertex trace
        # interpolates 2/3 of the nearer endpoint, 1/3 of the other.
        if temperature.any():
            ends = points[faces[temperature]].reshape(-1, dim)
            tags, temp = boundary(ends, np.repeat(normals[temperature], dim, axis=0))
            if np.any(np.asarray(tags) != "temperature"):
                raise ValueError("Use the face normal to disambiguate boundary corners.")
            node = np.broadcast_to(_real(temp), (len(ends),)).reshape(-1, dim)
            trace[temperature] = (2 * node + node[:, ::-1]) / 3
    else:
        # SYM2D3 imposes the supplied face-centre TIMP on every subface.
        trace[temperature] = values[temperature, None]
    return temperature, trace, heat


def solve_symmetric(points, cells, *, conductivity, source, boundary):
    """Solve div(K grad T) = source at simplex centres. No JIT, serial float64.

    points: (n, d), cells: (m, d+1), arbitrary vertex order, zero-based.
    conductivity: positive scalar, SPD (d,d), or per-cell data; source: scalar
    or per-cell. Both may be callables taking centres of shape (m,d).
    boundary(x, normal) returns (kind, value), scalar or shape (len(x),).
    kind = 'temperature' or 'flux' (-n.K.grad T per unit face measure).
    Boundary data sampled at face centres, except TRI3 Dirichlet which also
    uses endpoint temperatures. Use face normals at shared boundary corners.

    outward_heat[c,j] is integrated through the facet opposite cells[c,j].
    residual = sum(outward_heat) + source*volume. correction is the second
    linear update from these independently recovered fluxes, not applied.
    """
    points, cells = _real(points), np.asarray(cells)
    centers, volume, grad, others, faces, ids, areas, normal, exterior = _geometry(points, cells)
    prescribed, trace, heat = _conditions(points, faces, areas, normal, exterior, boundary)
    n, dim = centers.shape
    incidence = coo_matrix(
        (np.ones(ids.size), (np.repeat(np.arange(n), dim + 1), ids.ravel())), shape=(n, len(faces))
    ).tocsr()
    count, labels = connected_components(incidence @ incidence.T, directed=False)
    if len(np.unique(labels[np.any(prescribed[ids], axis=1)])) != count:
        raise ValueError("A temperature boundary is required on every connected component.")
    # At vertex i the trace point on face j is C+(x_i-x_j)/(d+1).
    # This is the 2D one-third rule; in 3D it follows from the edge-half
    # corner tetrahedron's area/volume factor times ALPHA=2/3. Integrating
    # -K grad T over each 1/d subface gives the following principal block,
    # with row and column i omitted. It is positive definite for SPD K.
    k = _tensor(conductivity, centers)
    block = (dim + 1) * volume[:, None, None] * (grad @ k @ grad.transpose(0, 2, 1))
    corner = block[:, others[:, :, None], others[:, None, :]]
    geometry = centers, volume, others, faces, ids, areas, normal, exterior
    conditions = prescribed, trace, heat, np.zeros(len(faces))
    return _balance(points, cells, geometry, corner, conditions, source, None)
