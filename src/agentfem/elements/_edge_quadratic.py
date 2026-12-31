# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Serendipity traces by restriction of Basix quadratic nodal spaces."""
from functools import lru_cache

import basix
import numpy as np


@lru_cache(maxsize=32)
def tabulation(cell, vertices, edges, degree):
    """Express full P2 nodal values in terms of vertices and edge midpoints."""
    kind = basix.CellType[cell]
    basis = basix.create_element(basix.ElementFamily.P, kind, 2, basix.LagrangeVariant.equispaced)
    topology = basix.topology(kind)
    points, weights = basix.make_quadrature(kind, degree)
    lift = np.zeros((basis.dim, len(vertices)+len(edges)))
    edge_ids = {tuple(sorted(pair)): len(vertices)+i for i, pair in enumerate(edges)}
    for dim, entities in enumerate(topology):
        for i, entity in enumerate(entities):
            if not basis.entity_dofs[dim][i]:
                continue
            row, = basis.entity_dofs[dim][i]
            corners = [vertices[j] for j in entity]
            if dim == 0:
                lift[row, corners[0]] = 1.
            elif dim == 1:
                lift[row, edge_ids[tuple(sorted(corners))]] = 1.
            else:
                # The centre of Q8 uses -1/4, +1/2. The centre of H20
                # uses -1/4, +1/4. There is no extra global equation.
                lift[row, corners] = -.25
                for (a, b), col in edge_ids.items():
                    if a in corners and b in corners:
                        lift[row, col] = 2./len(corners)
    data = basis.tabulate(1, points)[..., 0] @ lift
    # At a collapsed pyramid apex the limiting gradient depends on direction.
    # The four base corners sample the limits along all four straight edges.
    corners = basix.geometry(kind)
    if kind == basix.CellType.pyramid:
        corners = corners[corners[:, 2] == 0.]
    vertex_grad = basis.tabulate(1, corners)[1:, ..., 0] @ lift
    return weights, data[0], np.moveaxis(data[1:], 0, -1), np.moveaxis(vertex_grad, 0, -1)
