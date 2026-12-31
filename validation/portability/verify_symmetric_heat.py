# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent manufactured solutions on explicit substitute grids.

The two original Cast3M final meshes are unavailable. These are probes of
the same equations and gates, NOT an assertion of mesher or run parity.
"""

import json
from itertools import permutations

import numpy as np

from agentfem.finite_volume import solve_symmetric as solve
from validation.portability.volume_order import pomi_order


def bisect(points, cells):
    a, b, c = cells.T
    edges, ids = np.unique(
        np.sort(cells[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2), axis=0, return_inverse=True
    )
    ab, bc, ca = (len(points) + ids.reshape(-1, 3)).T
    fine = np.vstack(
        [np.column_stack(tri) for tri in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
    )
    return np.vstack((points, points[edges].mean(axis=1))), fine


def square():
    # Original side counts in counter-clockwise order; deterministic
    # substitute interior with spacing from the rounded mean side count.
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    counts = (2, 3, 4, 5)
    edges = [
        np.linspace(corners[i], corners[(i + 1) % 4], n, endpoint=False) for i, n in enumerate(counts)
    ]
    inner = np.linspace(0.0, 1.0, round(np.mean(counts)) + 1)[1:-1]
    points = np.vstack((*edges, np.array(np.meshgrid(inner, inner)).reshape(2, -1).T))
    # Freeze the first Qhull triangulation. Cocircular vertices have two
    # valid diagonals and the choice differed between macOS and Linux.
    return points, np.array(
        [
            [3, 16, 2],
            [16, 1, 2],
            [1, 14, 0],
            [22, 4, 5],
            [14, 13, 0],
            [13, 14, 12],
            [16, 15, 1],
            [15, 14, 1],
            [6, 22, 5],
            [4, 19, 3],
            [19, 16, 3],
            [22, 19, 4],
            [10, 8, 9],
            [10, 20, 8],
            [14, 17, 12],
            [17, 11, 12],
            [11, 17, 20],
            [10, 11, 20],
            [21, 6, 7],
            [6, 21, 22],
            [19, 15, 16],
            [15, 19, 18],
            [21, 19, 22],
            [19, 21, 18],
            [8, 20, 7],
            [20, 21, 7],
            [17, 15, 18],
            [15, 17, 14],
            [21, 17, 18],
            [20, 17, 21],
        ]
    )


def box(n):
    # Six Kuhn simplexes per unit-grid brick. Stretch only after meshing.
    index = np.arange((n + 1) ** 3).reshape((n + 1,) * 3)
    points = np.indices(index.shape).reshape(3, -1).T / n
    points[:, 2] *= 10
    base = index[:-1, :-1, :-1].ravel()
    cells = np.vstack(
        [
            base[:, None] + np.cumsum((0, *steps))[None, :]
            for steps in permutations((1, n + 1, (n + 1) ** 2))
        ]
    )
    return points, cells


def plane(points, cells, *, flux_sign=1):
    def exact(x):
        return np.exp(-x.sum(axis=1))

    def tensor(x):
        a, b = x.T
        return np.array([[2 + a, a], [a, 1 + b]]).transpose(2, 0, 1)

    def boundary(x, n):
        # Outward heat flow at boundary midpoints. Left edge is prescribed
        # at both vertices, including the corners.
        left = n[:, 0] < -0.5
        velocity = np.column_stack((2 + 2 * x[:, 0], 1 + x.sum(axis=1)))
        q = flux_sign * np.sum(velocity * n, axis=1) * exact(x)
        return np.where(left, "temperature", "flux"), np.where(left, exact(x), q)

    result = solve(
        points,
        cells,
        conductivity=tensor,
        boundary=boundary,
        source=lambda x: (3 * x[:, 0] + x[:, 1]) * exact(x),
    )
    delta = result.values - exact(result.centers)
    error = np.sqrt(np.average(delta**2, weights=result.volumes))
    return stats(result, error, np.max(abs(delta)))


def solid(points, cells, *, source_sign=1):
    def exact(x):
        return np.prod(np.sin(np.pi * x / [1.0, 1.0, 10.0]), axis=1)

    result = solve(
        points,
        cells,
        conductivity=1.0,
        source=lambda x: -source_sign * (2 + 1 / 10**2) * np.pi**2 * exact(x),
        boundary=lambda x, n: ("temperature", exact(x)),
    )
    target = exact(result.centers)
    delta = result.values - target
    return stats(
        result,
        np.linalg.norm(delta) / np.linalg.norm(target),
        np.max(abs(delta)) / np.max(abs(target)),
    )


def stats(r, error, peak):
    return {
        "cells": len(r.volumes),
        "h": float(np.mean(r.volumes) ** (1 / r.centers.shape[1])),
        "error": float(error),
        "peak": float(peak),
        "imbalance": float(np.max(abs(r.residual))),
        "subface_defect": float(np.max(abs(r.subface_defect), initial=0.0)),
        "second_update": float(np.max(abs(r.correction))),
    }


def assess(rows, limit):
    order = float(pomi_order(np.array([r["h"] for r in rows]), [r["error"] for r in rows]))
    return {
        "levels": rows,
        "order": order,
        "order_ok": int(order + 0.5) == 2,
        "limit": limit,
        "precision_ok": rows[-1]["error"] < limit,
        "correction_ok": max(row["second_update"] for row in rows) <= 1.0e-5,
    }


if __name__ == "__main__":
    coarse = square()
    refined = bisect(*coarse)
    first = assess([plane(*coarse), plane(*refined)], 0.004)
    second = assess([solid(*box(n)) for n in range(2, 13, 2)], 0.016605)
    wrong_flux = plane(*refined, flux_sign=-1)
    wrong_source = solid(*box(12), source_sign=-1)
    print(
        json.dumps(
            {
                "scope": "substitute meshes, not original deck receipts",
                "plane_volume_rms": first,
                "solid_relative_l2": second,
                "reversed_flux": wrong_flux,
                "reversed_source": wrong_source,
            },
            indent=2,
            allow_nan=False,
        )
    )
    for report, negative in ((first, wrong_flux), (second, wrong_source)):
        if not all(report[k] for k in ("order_ok", "precision_ok", "correction_ok")):
            raise SystemExit("A manufactured solution failed.")
        if negative["second_update"] > 1.0e-5 or negative["error"] < report["limit"]:
            raise SystemExit("The sign control must converge but fail the physical gate.")
