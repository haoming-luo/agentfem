# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Diamond gradient for cell-centred diffusion on straight-sided cells."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..backends._serial_factor import factorize
from ._common import _real


@dataclass(frozen=True)
class DiamondBalance:
    centers: np.ndarray
    volumes: np.ndarray
    values: np.ndarray
    faces: np.ndarray
    cell_faces: np.ndarray
    outward_heat: np.ndarray
    residual: np.ndarray
    correction: np.ndarray
    vertex_values: np.ndarray


def _local_faces(dim, width):
    if dim == 2 and width in (3, 4):
        indices = np.arange(width)
        return np.column_stack((indices, np.roll(indices, -1)))
    if dim == 3 and width == 4:
        return np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    if dim == 3 and width == 8:
        return np.array(
            [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        )
    raise ValueError("Expected TRI3/QUAD4 or TET4/HEX8 cells in VTK order.")


def _topology(x, cells):
    if (
        x.ndim != 2
        or cells.ndim != 2
        or cells.dtype.kind not in "ui"
        or not cells.size
        or cells.min() < 0
        or cells.max() >= len(x)
        or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid cell connectivity.")
    d = x.shape[1]
    facets = cells[:, _local_faces(d, cells.shape[1])]
    count, width, size = facets.shape
    facets = facets.reshape(-1, size)
    _, owner, ids, degree = np.unique(
        np.sort(facets, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    ids = ids.reshape(count, width)
    if np.any(degree > 2):
        raise ValueError("Non-manifold face.")
    faces = facets[owner]
    v = x[faces]
    xf, xc = v.mean(axis=1), x[cells].mean(axis=1)
    offsets = v - xf[:, None]
    if d == 2:
        normal = (v[:, 1] - v[:, 0])[:, ::-1] * [1.0, -1.0]
    else:
        normal = np.cross(offsets, np.roll(offsets, -1, axis=1)).sum(axis=1) / 2
    area = np.linalg.norm(normal, axis=1)
    if np.any(area <= 0):
        raise ValueError("Degenerate face.")
    normal /= area[:, None]
    span = np.linalg.norm(offsets, axis=2).max(axis=1)
    if np.any(abs(np.einsum("fij,fj->fi", offsets, normal)) > 1.0e-10 * span[:, None]):
        raise ValueError("Only planar faces are supported.")

    a = owner // width
    normal *= np.sign(np.einsum("fi,fi->f", normal, xf - xc[a]))[:, None]
    interior = degree == 2
    b = np.full(len(faces), -1, dtype=int)
    np.maximum.at(b, ids.ravel(), np.arange(count * width) // width)
    b[~interior] = -1
    signs = np.where(a[ids] == np.arange(count)[:, None], 1.0, -1.0)
    height = signs * np.einsum("cij,cij->ci", normal[ids], xf[ids] - xc[:, None])
    if np.any(height <= 32 * np.finfo(float).eps * span[ids]):
        raise ValueError("Overlapping or degenerate cells.")
    volumes = (height * area[ids]).sum(axis=1) / d
    incidence = coo_matrix(
        (signs.ravel(), (np.arange(count * width) // width, ids.ravel())), shape=(count, len(faces))
    ).tocsr()
    if np.any(
        np.linalg.norm(incidence @ (area[:, None] * normal), axis=1) > 1.0e-10 * area[ids].sum(axis=1)
    ):
        raise ValueError("Cell surface is not closed.")
    return xc, volumes, faces, ids, xf, normal, area, a, b, incidence


def _reconstruction(x, cells, centers, faces, xf, normal, exterior, kind, data, fixed, vertex_cells):
    # CLIM prescribes vertices directly. DIAMANT fits the others from
    # centres, using an extended ring at the boundary. DIAMAN2 fits both
    # centres and boundary data, with distance-weighted normal derivatives.
    incident = defaultdict(list)
    boundary = defaultdict(list)
    neighbors = defaultdict(set)
    for c, vertices in enumerate(cells):
        for i in vertices:
            incident[i].append(c)
    for f in exterior:
        for i in faces[f]:
            boundary[i].append(f)
    if fixed:
        for vertices in faces:
            for i in vertices:
                if i in boundary:
                    neighbors[i].update(vertices)
    row, col, coeff = [], [], []
    constant = np.zeros(len(x))
    for i, direct in incident.items():
        if i in fixed:
            constant[i] = fixed[i]
            continue
        by_vertex = vertex_cells[direct[0]]
        patch = direct
        if by_vertex and i in boundary:
            # Take the whole one-ring rather than stopping at the first
            # full-rank subset. Nearly collinear centres give unbounded
            # extrapolation weights despite nominal rank.
            patch = sorted({c for j in neighbors[i] for c in incident[j]})
        dx = centers[patch] - x[i]
        scale = np.linalg.norm(dx, axis=1).mean()
        design = np.column_stack((np.ones(len(dx)), dx / scale))
        constraints, values = [], []
        if not by_vertex:
            for f in boundary[i]:
                if kind[f] == "temperature":
                    constraints.append(np.r_[1.0, (xf[f] - x[i]) / scale])
                    values.append(data[f])
                elif kind[f] == "flux":
                    # RLENCO:288-301,354-359 uses the individual vertex
                    # to face distance on both sides, not a cell diameter.
                    length = np.linalg.norm(xf[f] - x[i])
                    constraints.append(np.r_[0.0, normal[f] * length / scale])
                    values.append(-data[f] * length)
        if constraints:
            design = np.vstack((design, constraints))
        target = np.eye(1, design.shape[1]).ravel()
        weights, _, rank, _ = np.linalg.lstsq(design.T, target, rcond=None)
        if rank < design.shape[1] or not np.allclose(
            design.T @ weights, target, atol=1.0e-11, rtol=0.0
        ):
            raise ValueError("Vertex reconstruction lacks independent data.")
        n = len(patch)
        row.extend([i] * n)
        col.extend(patch)
        coeff.extend(weights[:n])
        constant[i] = weights[n:] @ values
    return coo_matrix((coeff, (row, col)), shape=(len(x), len(cells))).tocsr(), constant


def _face_flux(x, xc, xf, faces, normal, area, a, b, k, node_map, offset, specified_flux, data):
    """RLECA1/RLENCF: affine fit through vertices and all adjacent centres."""
    width = faces.shape[1]
    weights = np.zeros((len(faces), width + 2))
    for shared in (True, False):
        idx = np.flatnonzero(((b >= 0) == shared) & ~specified_flux)
        if not len(idx):
            continue
        patch = [x[faces[idx]], xc[a[idx], None]]
        if shared:
            patch.append(xc[b[idx], None])
        dx = np.concatenate(patch, axis=1) - xf[idx, None]
        scale = np.linalg.norm(dx, axis=2).max(axis=1)
        design = np.concatenate((np.ones((*dx.shape[:2], 1)), dx / scale[:, None, None]), axis=2)
        inverse = np.linalg.pinv(design)
        derivative = np.einsum("fi,fij->fj", normal[idx], inverse[:, 1:, :])
        weights[idx, : dx.shape[1]] = -(k * area[idx] / scale)[:, None] * derivative
    rows = np.arange(len(faces))
    stencil = coo_matrix(
        (weights[:, :width].ravel(), (np.repeat(rows, width), faces.ravel())),
        shape=(len(faces), len(x)),
    ).tocsr()
    flux = (
        coo_matrix(
            (
                np.r_[weights[:, -2], weights[b >= 0, -1]],
                (np.r_[rows, rows[b >= 0]], np.r_[a, b[b >= 0]]),
            ),
            shape=(len(faces), len(xc)),
        ).tocsr()
        + stencil @ node_map
    )
    known = stencil @ offset
    known[specified_flux] = k * area[specified_flux] * data[specified_flux]
    return flux, known


def solve_diamond(points, cells, *, conductivity, source, boundary, vertex_temperatures=None):
    """Solve div(k grad T) = source, constant isotropic k > 0. No JIT.

    Cell vertices follow VTK order. Use planar faces. The callable
    boundary(face_centers, outward_normals) returns (kind, value); each
    is scalar or one entry per boundary face. Use 'flux' for outward
    -k grad T.n or 'temperature' for T. Alternatively use 'vertex' with
    zero placeholder on faces touching a node in vertex_temperatures
    (a mapping from global vertex index to temperature). No prescribed
    flux is then imposed on that face. Use just one temperature mode
    per connected component. Source is scalar, cell array or
    a function of cell centres. outward_heat is integrated per cell face.
    """
    x, cells = _real(points), np.asarray(cells)
    k = _real(conductivity)
    if k.ndim or k <= 0:
        raise ValueError("Expected a positive scalar conductivity.")
    xc, volumes, faces, ids, xf, normal, area, a, b, incidence = _topology(x, cells)
    exterior = np.flatnonzero(b < 0)
    tags, prescribed = boundary(xf[exterior], normal[exterior])
    if not np.isin(tags, ("temperature", "flux", "vertex")).all():
        raise ValueError("Unknown boundary condition.")
    kind = np.full(len(faces), "interior", dtype="U11")
    data = np.zeros(len(faces))
    kind[exterior], data[exterior] = tags, _real(prescribed)
    fixed = dict(vertex_temperatures or {})
    attached = kind == "vertex"
    if not np.all(np.isin(faces[attached], list(fixed)).any(axis=1)) or np.any(data[attached]):
        raise ValueError("Vertex faces require prescribed nodes and zero placeholder.")
    for node, t in fixed.items():
        if not isinstance(node, (int, np.integer)) or node not in faces[attached] or _real(t).ndim:
            raise ValueError("Expected a scalar temperature on an attached vertex.")
    count, labels = connected_components(incidence @ incidence.T, directed=False)
    if count > 1:
        component = np.full(len(x), -1)
        component[cells] = labels[:, None]
        if np.any(component[cells] != labels[:, None]):
            raise ValueError("Disconnected cell components must not share reconstruction vertices.")
    imposed = kind == "temperature"
    vertex_parts = np.bincount(labels[a[attached]], minlength=count) > 0
    face_parts = np.bincount(labels[a[imposed]], minlength=count) > 0
    if np.any(vertex_parts & face_parts):
        raise ValueError("Use either vertex or face temperatures on each connected component.")
    if not np.all(vertex_parts | face_parts):
        raise ValueError("Each component requires a prescribed temperature.")
    specified_flux = kind == "flux"
    data[specified_flux] /= k
    node_map, offset = _reconstruction(
        x, cells, xc, faces, xf, normal, exterior, kind, data, fixed, vertex_parts[labels]
    )

    flux, known = _face_flux(
        x, xc, xf, faces, normal, area, a, b, k, node_map, offset, specified_flux, data
    )
    load = _real(source(xc) if callable(source) else source)
    generation = -volumes * np.broadcast_to(load, volumes.shape)
    factor = factorize(incidence @ flux)
    values = factor.solve(generation - incidence @ known)
    heat = flux @ values + known
    residual = incidence @ heat - generation
    correction = factor.solve(-residual)
    result = node_map @ values + offset
    if not all(np.isfinite(v).all() for v in (values, result, heat, residual, correction)):
        raise ArithmeticError("Nonfinite finite-volume solution.")
    outward = heat[ids] * np.where(a[ids] == np.arange(len(cells))[:, None], 1.0, -1.0)
    return DiamondBalance(xc, volumes, values, faces, ids, outward, residual, correction, result)
