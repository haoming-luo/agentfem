# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Six 1 × 2 × 2 blocks, straight edges, quadratic VTK node order."""

import numpy as np
from agentfem import mesh


def specimen():
    xyz = [
        (x, y, z)
        for z in (0.0, 2.0, 4.0, 6.0)
        for y in (0.0, 2.0, 4.0)
        for x in (0.0, 1.0)
    ]
    xyz.extend([(0.5, 1.0, 1.0), (0.5, 3.0, 3.0), (0.5, 1.0, 5.0)])

    # Corner indices of a block, counterclockwise in the horizontal plane.
    def brick(start):
        return tuple(start + i for i in (0, 1, 3, 2, 6, 7, 9, 8))

    pyramids, tetrahedra = [], []
    for start, apex in ((0, 24), (8, 25), (12, 26)):
        a, b, c, d, e, f, g, h = brick(start)
        for face in ((a, e, f, b), (d, c, g, h), (a, d, h, e), (b, f, g, c)):
            pyramids.append((*face, apex))
        if apex == 25:
            # Each horizontal face meets ONE intact quadrilateral outside.
            for tri in ((d, b, c), (d, a, b), (h, g, f), (h, f, e)):
                tetrahedra.append((*tri, apex))
        else:
            pyramids.extend([(a, b, c, d, apex), (e, h, g, f, apex)])
    a, b, c, d, e, f, g, h = brick(2)
    wedges = [(e, a, h, f, b, g), (a, d, h, b, c, g)]

    points, body = mesh.quadratic_nodes(
        xyz,
        {
            "pyramid13": pyramids,
            "tetra10": tetrahedra,
            "hexahedron20": [brick(6), brick(14)],
            "wedge15": wedges,
            "quad8": [brick(k)[4:] for k in (12, 14)],
        },
    )
    top = {"quad8": body.pop("quad8")}
    return points, body, top


def source_nodes(xyz, body):
    """Nodes of the top six pyramids and brick, not all nodes with z >= 4."""
    return np.unique(
        np.concatenate(
            [
                cells[(xyz[cells, 2] >= 4.0).all(axis=1)].ravel()
                for cells in body.values()
            ]
        )
    )
