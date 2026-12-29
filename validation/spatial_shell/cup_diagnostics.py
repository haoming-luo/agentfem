# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Separate path geometry, material extension and gauge convention on the Q1 quadrant."""
import numpy as np


def _stations(x, u, cells):
    """Return corner orderings along a connected bisector on a structured grid."""
    x, u, cells = map(np.asarray, (x, u, cells))
    if (x.ndim != 2 or x.shape[1] != 3 or u.shape != x.shape or cells.ndim != 2
            or cells.shape[1] != 4 or not np.issubdtype(cells.dtype, np.integer)
            or np.any(cells < 0) or np.any(cells >= len(x)) or not np.isfinite(x+u).all()):
        raise ValueError("Expected finite XYZ positions and four-node connectivity")
    on = abs(x[:, 0]-x[:, 1]) < 1.e-8
    sel = cells[on[cells].sum(axis=1) == 2]
    # Sort corners by reference X+Y. The two off-diagonal nodes are interchangeable.
    sel = np.take_along_axis(sel, x[sel, :2].sum(axis=2).argsort(axis=1), axis=1)
    sel = sel[x[sel[:, 0], 0].argsort()]
    if (not len(sel) or not on[sel[:, [0, 3]]].all() or len(sel)+1 != on.sum()
            or not np.array_equal(sel[1:, 0], sel[:-1, 3])
            or not np.allclose(x[sel[0, 0]], 0.) or not np.allclose(u[sel[0, 0], :2], 0.)
            or not np.allclose(x[sel[:, 0]]+x[sel[:, 3]], x[sel[:, 1]]+x[sel[:, 2]], atol=1.e-8, rtol=0.)):
        raise ValueError("Expected a connected square-grid diagonal from the symmetry centre")
    return x, x+u, sel


def diagonal_profile(x, u, cells):
    """Centre-of-cell isochoric estimate, separate from a through-thickness stress update."""
    x, y, sel = _stations(x, u, cells)

    def area(nodes):
        a, b, c, d = nodes[sel].transpose(1, 0, 2)
        return .5*np.linalg.norm(np.cross(d-a, b-c), axis=1)

    reference, current = area(x), area(y)
    if min(reference.min(), current.min()) <= 0.:
        raise ValueError("Collapsed diagonal cell")
    stations = np.linalg.norm(x[sel].mean(axis=1), axis=1)
    return stations, np.log(reference/current)


def diagonal(x, u, cells, order=12):
    """Integrate the curved Q1 diagonal of each square, without replacing it by a chord."""
    x, y, sel = _stations(x, u, cells)
    a, b, c, d = y[sel].transpose(1, 0, 2)
    # y(s) = (1-s)^2 a + s(1-s)(b+c) + s^2 d.
    xi, w = np.polynomial.legendre.leggauss(order)
    tangent = d-a + xi[:, None, None]*(a-b-c+d)
    length = float(.5*w @ np.linalg.norm(tangent, axis=2).sum(axis=1))
    end = sel[-1, 3]
    original = float(np.linalg.norm(x[end]))
    projection = float(y[end, :2].sum()/np.sqrt(2))
    return dict(path_mm=length, projection_loss_mm=length-projection,
                extension_mm=length-original, draw_mm=original-projection,
                off_axis_mm=float((y[end, 0]-y[end, 1])/np.sqrt(2)))


def edge_intersection(x, u):
    """Alternate gauge only. Intersect the deformed free edges with the fixed bisector."""
    y = x+u
    hits = []
    for dim in (0, 1):
        ids = np.flatnonzero(np.abs(x[:, dim]-x[:, dim].max()) < 1.e-8)
        edge = y[ids[np.argsort(x[ids, 1-dim])], :2]
        delta = edge[:, 0]-edge[:, 1]
        hits.extend(edge[np.abs(delta) <= 1.e-9, 0])
        for i in np.flatnonzero(delta[:-1]*delta[1:] < 0.):
            t = delta[i]/(delta[i]-delta[i+1])
            hits.append((1-t)*edge[i, 0]+t*edge[i+1, 0])
    if not hits or np.ptp(hits) > 1.e-8:
        raise ValueError("Expected a unique diagonal intersection with the free edges")
    return float((x[:, 0].max()-hits[0])*np.sqrt(2))
