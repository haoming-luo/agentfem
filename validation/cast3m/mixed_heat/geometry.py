# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Two blocks across, three high, straight edges, quadratic VTK node order."""

import numpy as np
from agentfem import mesh


def specimen(*, depth=1.0, width=4.0, levels=(0.0, 2.0, 4.0, 6.0)):
    """Default dimensions reproduce the independent moment check's mesh."""
    if depth <= 0 or width <= 0 or len(levels) != 4 or not np.all(np.diff(levels) > 0):
        raise ValueError("Use positive depth and width and four increasing levels.")
    xyz = [
        (x, y, z)
        for z in levels
        for y in (0.0, width / 2, width)
        for x in (0.0, depth)
    ]
    # Place the pyramid apex in the centre of each subdivided block.
    xyz.extend(
        (depth / 2, fraction * width, (lo + hi) / 2)
        for fraction, lo, hi in zip((0.25, 0.75, 0.25), levels[:-1], levels[1:], strict=True)
    )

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
