# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Vertex-local trace elimination, global balance and independent flux recovery."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix

from ..backends._serial_factor import SingularSystem, factorize
from ._common import _real


@dataclass(frozen=True)
class MPFABalance:
    values: np.ndarray
    correction: np.ndarray
    centers: np.ndarray
    volumes: np.ndarray
    faces: np.ndarray
    cell_faces: np.ndarray
    areas: np.ndarray
    trace: np.ndarray
    outward_heat: np.ndarray
    outward_transport: np.ndarray
    residual: np.ndarray
    subface_defect: np.ndarray


def _condense(cells, incident, faces, ids, block, conditions, boundary_flow, rhs):
    """Eliminate conductive traces within each vertex star."""
    prescribed, fixed, offset, exchange = conditions
    rows, cols, entries, recovery = [], [], [], []
    order = np.argsort(cells.ravel())
    ci, corner = np.unravel_index(order, cells.shape)
    begin = 0
    for end in np.cumsum(np.bincount(cells.ravel().astype(np.intp))):
        if end == begin:
            continue
        c, i = ci[begin:end], corner[begin:end]
        vertex = cells[c[0], i[0]]
        begin = end
        j = incident[i]
        face, ix = np.unique(ids[c[:, None], j], return_inverse=True)
        ix = ix.reshape(j.shape)
        slot = (faces[face] == vertex).argmax(axis=1)
        local = block[c, i]
        # Each corner sends H (T - t) to its d subfaces. Assemble one
        # equation per subface, with Robin exchange on the diagonal.
        H = np.diag(exchange[face])
        np.add.at(H, (ix[:, :, None], ix[:, None, :]), local)
        B = np.zeros((len(face), len(c)))
        B[ix, np.arange(len(c))[:, None]] = local.sum(axis=2)
        base = fixed[face, slot]
        free = ~prescribed[face]
        E = np.zeros_like(B)
        if np.any(free):
            loads = np.column_stack((B, -offset[face] - H @ base))
            try:
                lift = np.linalg.solve(H[np.ix_(free, free)], loads[free])
            except np.linalg.LinAlgError as exc:
                raise ValueError("Singular MPFA trace system at a vertex.") from exc
            E[free] = lift[:, :-1]
            base[free] = lift[:, -1]
        # Non-symmetric: cell balance requires column sums, not B.T.
        # Boundary transport uses the same traces, including the lift.
        C = np.zeros_like(B)
        C[ix, np.arange(len(c))[:, None]] = local.sum(axis=1) - boundary_flow[face[ix]]
        stiffness = np.diag(B.sum(axis=0)) - C.T @ E
        rhs[c] += C.T @ base
        rows.append(np.repeat(c, len(c)))
        cols.append(np.tile(c, len(c)))
        entries.append(stiffness.ravel())
        recovery.append((face, slot, c, base, E))
    matrix = coo_matrix(
        (np.concatenate(entries), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(cells), len(cells)),
    ).tocsr()
    matrix.eliminate_zeros()
    return matrix, recovery


def _balance(points, cells, geometry, block, conditions, source, velocity):
    center, vol, incident, faces, ids, area, normal, exterior = geometry
    sign = np.sign(
        np.einsum("mfd,mfd->mf", points[faces].mean(axis=1)[ids] - center[:, None, :], normal[ids])
    )
    n, d = center.shape
    mid = points[faces].mean(axis=1)
    load = np.broadcast_to(_real(source(center) if callable(source) else source), (n,)) * vol
    rhs = -load
    flow = np.zeros(len(mid))
    if velocity is not None:
        v = _real(velocity(mid) if callable(velocity) else velocity)
        if v.shape not in ((d,), mid.shape):
            raise ValueError("Expected one velocity vector per face.")
        flow = area * np.sum(v * normal, axis=1)
    matrix, recovery = _condense(
        cells, incident, faces, ids, block, conditions, np.where(exterior, flow / d, 0.0), rhs
    )
    if velocity is not None:
        indices = (np.repeat(np.arange(n), ids.shape[1]), ids.ravel())
        weights = (sign * np.where(exterior, 0.0, flow / 2)[ids]).ravel()
        transport = coo_matrix((weights, indices), shape=(n, len(mid))).tocsr()
        neighbors = coo_matrix((np.ones(ids.size), indices), shape=transport.shape).tocsr()
        matrix += transport @ neighbors.T
    # A signed exchange law can cancel an entire row in the Schur
    # complement. A one-row LU has no other pivot to compare against.
    prescribed, _, offset, exchange = conditions
    if np.any(exchange < 0):
        original = np.abs(block).sum(axis=(1, 2, 3))
        remaining = np.asarray(abs(matrix).sum(axis=1)).ravel()
        if np.any(remaining <= np.finfo(float).eps * block.shape[1] * original):
            raise SingularSystem("Singular heat balance after Robin trace elimination.")
    factor = factorize(matrix)
    values = factor.solve(rhs)
    trace = np.zeros(faces.shape)
    for face, slot, c, base, E in recovery:
        trace[face, slot] = base + E @ values[c]
    defect = -offset[:, None] - exchange[:, None] * trace
    heat = np.zeros(ids.shape)
    for i, j in enumerate(incident):
        face = ids[:, j]
        slot = (faces[face] == cells[:, i, None, None]).argmax(axis=2)
        flux = np.einsum("mjk,mk->mj", block[:, i], values[:, None] - trace[face, slot])
        heat[:, j] += flux
        np.add.at(defect, (face, slot), flux)
    carried = np.zeros(len(mid))
    np.add.at(carried, ids, values[:, None] / 2)
    carried[exterior] = trace[exterior].mean(axis=1)
    advection = sign * (flow * carried)[ids]
    residual = (heat + advection).sum(axis=1) + load
    correction = factor.solve(-residual)
    if not all(np.isfinite(a).all() for a in (values, trace, heat, advection, residual, correction)):
        raise ArithmeticError("Nonfinite MPFA solution.")
    return MPFABalance(
        values,
        correction,
        center,
        vol,
        faces,
        ids,
        area,
        trace,
        heat,
        advection,
        residual,
        defect[~prescribed],
    )
