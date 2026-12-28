# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Straight, edge-nodal quadratic connectivity. No spatial merging."""

import numpy as np


def _edges(count):
    return tuple((i, (i+1) % count) for i in range(count))


def _layers(count):
    return (*_edges(count), *((a+count, b+count) for a, b in _edges(count)),
            *((i, i+count) for i in range(count)))


# VTK corner positions in Basix order, then edge endpoints in VTK order.
_LAYOUT = {
    "triangle6": ("triangle", (0, 1, 2), _edges(3)),
    "quad8": ("quadrilateral", (0, 1, 3, 2), _edges(4)),
    "tetra10": ("tetrahedron", (0, 1, 2, 3), (*_edges(3), (0, 3), (1, 3), (2, 3))),
    "pyramid13": ("pyramid", (0, 1, 3, 2, 4), (*_edges(4), (0, 4), (1, 4), (2, 4), (3, 4))),
    "wedge15": ("prism", tuple(range(6)), _layers(3)),
    "hexahedron20": ("hexahedron", (0, 1, 3, 2, 4, 5, 7, 6), _layers(4)),
}


def _connectivity(kind, cells, count, *, quadratic):
    if kind not in _LAYOUT:
        raise ValueError(f"Unsupported quadratic cell {kind!r}. Choose one of {tuple(_LAYOUT)}.")
    _, vertices, edges = _LAYOUT[kind]
    width = len(vertices) + (len(edges) if quadratic else 0)
    ids = np.asarray(cells)
    if (np.ma.isMaskedArray(cells) or ids.ndim != 2 or not len(ids) or ids.shape[1] != width
            or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= count
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError(f"Expected {width} distinct zero-based node indices per {kind} cell.")
    return ids.astype(np.int64, copy=False)


def _coordinates(points):
    xyz = np.asarray(points)
    if (np.ma.isMaskedArray(points) or xyz.ndim != 2 or not len(xyz) or xyz.shape[1] not in (2, 3)
            or xyz.dtype.kind not in "fiu" or not np.isfinite(xyz).all()):
        raise ValueError("Expected a finite 2D or 3D coordinate table.")
    return np.asarray(xyz, dtype=float)


def quadratic_nodes(coordinates, corners):
    """Elevate VTK corner blocks to quadratic nodes, sharing IDs on common edges.

    Return (points, cells). Pass a mapping from target type (triangle6,
    quad8, tetra10, pyramid13, wedge15 or hexahedron20) to zero-based
    corner rows. Include boundary blocks in the same call. Input vertices
    retain their order; coincident vertices with distinct IDs stay separate.
    """
    xyz = _coordinates(coordinates)
    if not corners:
        raise ValueError("At least one corner block is required.")
    mids, blocks = {}, {}
    for kind, rows in corners.items():
        ids = _connectivity(kind, rows, len(xyz), quadratic=False)
        _, vertices, edges = _LAYOUT[kind]
        if len(vertices) > 4 or kind == "tetra10":
            if xyz.shape[1] != 3:
                raise ValueError("Volume elements require 3D coordinates.")
        pairs = np.sort(ids[:, edges], axis=2).reshape(-1, 2)
        indices = [mids.setdefault(tuple(pair), len(xyz)+len(mids)) for pair in pairs]
        blocks[kind] = np.column_stack((ids, np.reshape(indices, (len(ids), -1))))
    endpoints = np.array(list(mids))
    return np.vstack((xyz, xyz[endpoints].mean(axis=1))), blocks


def _check_traces(blocks, *, matching):
    """Check node identity even for an explicitly nonconforming comparison."""
    import basix
    from .neighborhood import _split_face_layouts

    corners, by_edge, by_node, layouts = set(), {}, {}, []
    for block in blocks:
        cell, vertices, edges = _LAYOUT[block.kind]
        ids = block.cells
        corners.update(ids[:, :len(vertices)].ravel())
        for j, pair in enumerate(edges, start=len(vertices)):
            for edge, mid in zip(np.sort(ids[:, pair], axis=1), ids[:, j]):
                key = tuple(edge)
                if by_edge.setdefault(key, mid) != mid or by_node.setdefault(mid, key) != key:
                    raise ValueError("AFM-BLOCK-TRACE: each edge must share one unique midpoint ID.")
        if matching:
            layouts.append((ids[:, vertices], basix.topology(basix.CellType[cell])[2]))
    if corners.intersection(by_node):
        raise ValueError("AFM-BLOCK-TRACE: an edge midpoint is also used as a corner.")
    return _split_face_layouts(layouts)
