# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Manufactured solutions for cell-centred diamond diffusion."""

import json

import numpy as np

from agentfem.finite_volume import solve_diamond
from validation.portability.volume_order import pomi_order
from validation.portability.volume_grids import cube, graded_square, coarse_square, _quarters


def sector(n, dim):
    radii = np.linspace(1.0, 2.0, n + 1)
    theta = np.array([0.0, 1.0 / n])
    rays = np.column_stack((np.cos(theta), np.sin(theta)))
    points = (radii[:, None, None] * rays).reshape(-1, 2)
    cells = 2 * np.arange(n)[:, None] + [0, 2, 3, 1]
    if dim == 3:
        size = len(points)
        points = np.column_stack((np.tile(points, (2, 1)), np.repeat([0.0, 1.0 / n], size)))
        cells = np.column_stack((cells, cells + size))
    return points, cells


def radial(n, dim):
    points, cells = sector(n, dim)

    def exact(x):
        return np.log(np.sum(x[:, :2] ** 2, axis=1))

    def boundary(x, normal):
        r2 = np.sum(x[:, :2] ** 2, axis=1)
        # The decks disable the analytic gradient. On the two chords
        # use TIMP at the inner centre and QIMP = -1 on the outer face.
        inner = np.cos(0.5/n)**2
        fixed = np.isclose(r2, inner, rtol=0., atol=1.e-12)
        outer = np.isclose(r2, 4*inner, rtol=0., atol=1.e-12)
        if fixed.sum() != 1 or outer.sum() != 1:
            raise ValueError("Expected one inner and one outer chord.")
        flux = np.where(outer, -1., 0.)
        return np.where(fixed, "temperature", "flux"), np.where(fixed, exact(x), flux)

    result = solve_diamond(points, cells, conductivity=1.0, source=0.0, boundary=boundary)
    return measure(result, exact)


def square(level, *, vertex):
    p, cells = coarse_square() if vertex else graded_square()
    sigma = 0.15 / 6 if vertex else 0.2 / 5
    interior = np.all((p > 0.0) & (p < 1.0), axis=1)
    p[interior] += np.random.default_rng(0).normal(0.0, sigma, (interior.sum(), 2))
    for _ in range(level):
        p, cells = _quarters(p, cells)
    a, b, c, d = np.sqrt([2.0, 3.0, 5.0, 1.5]) if vertex else (1.9, 1.17, 1.19, 1.11)

    def exact(x):
        return a * x[:, 0] + b * x[:, 1] + c * x[:, 0] * x[:, 1] + d

    def boundary(x, normal):
        q = -np.sum(([a, b] + c * x[:, ::-1]) * normal, axis=1)
        nearest = np.argsort(np.linalg.norm(x, axis=1))
        fixed = np.zeros(len(x), dtype=bool)
        fixed[nearest[: 2 if vertex else 1]] = True
        tag = "vertex" if vertex else "temperature"
        return np.where(fixed, tag, "flux"), np.where(fixed, 0.0 if vertex else exact(x), q)

    result = solve_diamond(
        p,
        cells,
        conductivity=1.0,
        source=0.0,
        boundary=boundary,
        vertex_temperatures={0: d} if vertex else None,
    )
    return measure(result, exact)


def solid(n):
    a, b, c, d, e = np.sqrt([2.0, 3.0, 5.0, 1.5, 7.0])

    def exact(x):
        return x @ [a, b, c] + d + e * x.prod(axis=1)

    def boundary(x, normal):
        grad = [a, b, c] + e * x[:, [1, 2, 0]] * x[:, [2, 0, 1]]
        fixed = x[:, 2] == 0.0
        return (
            np.where(fixed, "temperature", "flux"),
            np.where(fixed, exact(x), -np.sum(grad * normal, axis=1)),
        )

    return measure(solve_diamond(*cube(n), conductivity=1.0, source=0.0, boundary=boundary), exact)


def measure(result, exact):
    diff = result.values - exact(result.centers)
    volume = result.volumes
    return dict(
        cells=len(volume),
        h=volume.mean() ** (1 / result.centers.shape[1]),
        error=np.sqrt(np.average(diff**2, weights=volume)),
        residual=np.max(abs(result.residual) / volume),
    )


def assess(rows, limit, minimum):
    order = pomi_order(np.array([r["h"] for r in rows]), [r["error"] for r in rows])
    return dict(
        levels=rows,
        order=order,
        minimum=minimum,
        limit=limit,
        passed=bool(
            order > minimum
            and rows[-1]["error"] < limit
            and max(r["residual"] for r in rows) <= 1.0e-5
        ),
    )


def run():
    return {
        "equ_chaleur2D_VF": assess([square(n, vertex=True) for n in range(4)], 0.001, 1.5),
        "equ_chaleur2D_VF2": assess([square(n, vertex=False) for n in (2, 3)], 0.001, 1.5),
        "equ_chaleur3D_VF2": assess([solid(n) for n in (5, 6)], 0.01, 1.1),
        **{
            f"equ_chaleur{d}D_VFcyl": assess([radial(n, d) for n in range(26, 30)], 0.01, 1.1)
            for d in (2, 3)
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
