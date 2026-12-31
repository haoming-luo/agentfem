# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic substitute meshes for the finite-volume manufactured solutions."""

from itertools import permutations

import numpy as np


def cube(count):
    """Unit cube; conventional six Freudenthal tetrahedra per brick, no diagonal search."""
    points = np.indices((count + 1,) * 3).reshape(3, -1).T / count
    grid = np.arange(len(points)).reshape((count + 1,) * 3)
    anchors = grid[:-1, :-1, :-1].ravel()
    stride = np.array([(count + 1) ** 2, count + 1, 1])
    blocks = []
    for order in permutations(range(3)):
        steps = np.r_[0, np.cumsum(stride[list(order)])]
        blocks.append(anchors[:, None] + steps)
    cells = np.vstack(blocks)
    inverted = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]]) < 0
    cells[inverted] = cells[inverted][:, [0, 2, 1, 3]]
    return points, cells


def _quarters(points, cells):
    pts = points.tolist()
    mids = {}
    refined = []
    for a, b, c, d in cells:
        edge = []
        for i, j in ((a, b), (b, c), (c, d), (d, a)):
            key = tuple(sorted((i, j)))
            if key not in mids:
                mids[key] = len(pts)
                pts.append((points[i] + points[j]) / 2)
            edge.append(mids[key])
        p, q, r, s = edge
        e = len(pts)
        pts.append(points[[a, b, c, d]].mean(axis=0))
        refined.extend(((a, p, e, s), (p, b, q, e), (e, q, c, r), (s, e, r, d)))
    return np.asarray(pts), np.asarray(refined)


def graded_square():
    """Gmsh 4.15.2 algorithm 8 + recombination 1; original 2/3/4/5 edge counts.
    Snap boundary vertices to their exact fractions; keep the generated interior.
    Freezing this alternate mesh avoids a Gmsh dependency and run-to-run variation.
    """
    points = np.array(
        [
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1],
            [0.5, 0],
            [1, 1 / 3],
            [1, 2 / 3],
            [0.75, 1],
            [0.5, 1],
            [0.25, 1],
            [0, 0.8],
            [0, 0.6],
            [0, 0.4],
            [0, 0.2],
            [0.18376237076029397, 0.5601537706381273],
            [0.6595516966171838, 0.38764351528021035],
            [0.45972886529083085, 0.7346315770285697],
            [0.13611858771049612, 0.4142733343645375],
            [0.22321955762817117, 0.7715662576995989],
            [0.7190680359534521, 0.697783334314605],
            [0.387960480528351, 0.48125655284151175],
            [0.24000492892922198, 0.29200816651170675],
        ]
    )
    cells = np.array(
        [
            [20, 15, 19, 16],
            [20, 16, 18, 14],
            [21, 4, 15, 20],
            [6, 2, 7, 19],
            [9, 3, 10, 18],
            [19, 15, 5, 6],
            [4, 1, 5, 15],
            [18, 16, 8, 9],
            [19, 7, 8, 16],
            [17, 14, 11, 12],
            [18, 10, 11, 14],
            [14, 17, 21, 20],
            [12, 13, 21, 17],
            [13, 0, 4, 21],
        ]
    )
    return points, cells


def coarse_square():
    """3/4/5/6 edge counts. Same Gmsh recipe, two triangles and their
    neighbouring quad retiled as two quads on the same six vertices.
    """
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    edges = [
        np.linspace(x, corners[(i + 1) % 4], i + 3, endpoint=False)[1:] for i, x in enumerate(corners)
    ]
    interior = [
        [0.17770345632902215, 0.6460013547927511],
        [0.6325243556757358, 0.38522968461158896],
        [0.37606270542589876, 0.8056647380139886],
        [0.16311264901062414, 0.478473584978303],
        [0.1364591440939621, 0.3565256409246207],
        [0.7798058631619316, 0.7821682089203449],
        [0.18812480962772635, 0.8211138068111438],
        [0.277770280744894, 0.23775703699365272],
        [0.3511211657066604, 0.4356413618295581],
        [0.5704557518613732, 0.79460537817623],
        [0.7546414508735928, 0.6239794858562511],
        [0.350690896312326, 0.6159758010443857],
        [0.5369278987776865, 0.2151624848996412],
        [0.5183694418636983, 0.5652173669598872],
    ]
    cells = [
        [5, 1, 6, 30],
        [6, 7, 19, 30],
        [29, 31, 27, 20],
        [22, 25, 26, 21],
        [7, 28, 31, 19],
        [20, 24, 18, 29],
        [23, 28, 7, 8],
        [20, 27, 10, 11],
        [8, 2, 9, 23],
        [12, 3, 13, 24],
        [9, 10, 27, 23],
        [24, 20, 11, 12],
        [24, 13, 14, 18],
        [19, 26, 25, 30],
        [26, 29, 18, 21],
        [22, 21, 15, 16],
        [31, 28, 23, 27],
        [14, 15, 21, 18],
        [5, 30, 25, 4],
        [25, 22, 16, 17],
        [19, 31, 29, 26],
        [25, 17, 0, 4],
    ]
    return np.vstack((corners, *edges, interior)), np.array(cells)
