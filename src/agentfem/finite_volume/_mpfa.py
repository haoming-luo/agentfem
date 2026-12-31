# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Steady cell-centred MPFA-O with a separate centred transport term.

The local gradient uses face centres (NORV2/NOR2D3), not VFSYM's shifted
points. Different vertices of a face carry independent traces evaluated
at the same physical point. Enforce the conductive law on each subface
before adding transport, as in NOR4D3's CENTRE option.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._common import _real, _tensor
from ._symmetric import _geometry
from ._multipoint import _balance


def _mesh(points, cells):
    if points.shape[1:] != (2,) or cells.shape[1:] != (4,):
        center, vol, _, incident, *geometry = _geometry(points, cells)
        return center, vol, incident, *geometry

    if cells.dtype.kind not in "iu" or not cells.size or cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("Invalid quad connectivity.")
    x = points[cells]
    edge = np.roll(x, -1, axis=1) - x
    turns = np.linalg.det(np.stack((edge, np.roll(edge, -1, axis=1)), axis=-2))
    sign = np.sign(turns[:, :1])
    length = np.linalg.norm(edge, axis=2)
    if np.any(sign * turns <= 32 * np.finfo(float).eps * length.max(axis=1, keepdims=True) ** 2):
        raise ValueError("Expected strictly convex quadrilaterals in cyclic order.")
    volume = np.abs(np.linalg.det(np.stack((x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=1))) / 2
    facets = np.sort(np.stack((cells, np.roll(cells, -1, axis=1)), axis=2), axis=2)
    faces, first, ids, count = np.unique(
        facets.reshape(-1, 2), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    ids = ids.reshape(cells.shape)
    normals = np.stack((edge[:, :, 1], -edge[:, :, 0]), axis=2) * (sign / length)[:, :, None]
    closure = np.zeros((len(faces), 2))
    np.add.at(closure, ids, normals)
    if np.any(count > 2) or np.any(np.linalg.norm(closure[count == 2], axis=1) > 1.0e-9):
        raise ValueError("Non-manifold edge or overlapping quadrilaterals.")
    incident = np.array([[3, 0], [0, 1], [1, 2], [2, 3]])
    return (
        x.mean(axis=1),
        volume,
        incident,
        faces,
        ids,
        length.ravel()[first],
        normals.reshape(-1, 2)[first],
        count == 1,
    )


def _boundary(boundary, mid, normals, exterior, areas, ids):
    kinds, data, coeff = boundary(mid[exterior], normals[exterior])
    kinds = np.broadcast_to(kinds, (int(exterior.sum()),))
    if not np.isin(kinds, ("temperature", "flux", "robin")).all():
        raise ValueError("Set each exterior face to temperature, flux, or robin.")
    prescribed = np.zeros(len(mid), dtype=bool)
    prescribed[exterior] = kinds == "temperature"
    trace = np.zeros(len(mid))
    trace[exterior] = np.where(kinds == "temperature", _real(data), 0.0)
    # Integrated outward conductive flux = offset + exchange * trace.
    weight = areas[exterior] / mid.shape[1]
    offset = np.zeros(len(mid))
    offset[exterior] = weight * np.where(
        kinds == "robin", -_real(data), np.where(kinds == "flux", _real(data), 0.0)
    )
    exchange = np.zeros(len(mid))
    exchange[exterior] = weight * np.where(kinds == "robin", _real(coeff), 0.0)
    incidence = coo_matrix(
        (np.ones(ids.size), (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel())),
        shape=(len(ids), len(mid)),
    ).tocsr()
    n, labels = connected_components(incidence @ incidence.T, directed=False)
    anchored = (prescribed | (exchange != 0))[ids].any(axis=1)
    if len(np.unique(labels[anchored])) != n:
        raise ValueError("Each component needs a temperature or nonzero Robin coefficient.")
    return prescribed, np.broadcast_to(trace[:, None], mid.shape), offset, exchange


def solve_mpfa(points, cells, *, conductivity, source, boundary, velocity=None):
    """Solve div(K grad T - velocity T) = source on a conforming mesh.

    Supply (n,d) coordinates and zero-based connectivity of TRI3, TET4 or
    cyclic convex QUAD4. Conductivity (positive scalar or SPD tensor) and
    source (scalar) may be constant, per cell, or functions of cell centres.
    velocity(x) returns vectors at all face centres. boundary(x,n) gets
    exterior face centres and outward unit normals; return kind, value,
    coefficient (scalar or per face). 'temperature' fixes T; 'flux' fixes
    outward conductive flux density -n.K.grad(T); 'robin' sets that flux
    to coefficient*T - value. Signed Robin coefficients are allowed.

    Returns cell temperatures and an unapplied second linear correction
    computed from recovered fluxes. Both outward arrays contain integrated
    cell-face fluxes. The residual sums them and adds source times volume.
    """
    points, cells = _real(points), np.asarray(cells)
    center, vol, incident, faces, ids, area, normal, exterior = _mesh(points, cells)
    n, d = center.shape
    mid = points[faces].mean(axis=1)
    conditions = _boundary(boundary, mid, normal, exterior, area, ids)
    k = _tensor(conductivity, center)
    delta = mid[ids] - center[:, None, :]
    sign = np.sign(np.einsum("mfd,mfd->mf", delta, normal[ids]))
    outward = normal[ids] * (sign * area[ids] / d)[:, :, None]
    # For each corner, the d rows of D join the centre to incident face
    # centres. Its gradient is inv(D) @ (t - T); integrate on 1/d of each face.
    block = outward[:, incident] @ k[:, None] @ np.linalg.inv(delta[:, incident])
    geometry = center, vol, incident, faces, ids, area, normal, exterior
    return _balance(points, cells, geometry, block, conditions, source, velocity)
