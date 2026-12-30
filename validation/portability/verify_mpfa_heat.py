# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent load, mesh and score definitions for three Cast3M finite-volume decks.

No solver lives here.  Coordinates are row vectors; face normals are outward
unit normals, and flux denotes *conductive* heat leaving the domain.
"""

from validation.portability.volume_grids import cube, graded_square, _quarters
from validation.portability.volume_order import pomi_order
from math import factorial
import argparse
import json

import numpy as np

CUBE = "equ_chaleur3D_VF"
TRANSPORT = "equ_chaleur3D_VFconv"
SQUARE = "equ_chaleurVF2_dirneummixte"
DECKS = (CUBE, TRANSPORT, SQUARE)
DIGESTS = {
    CUBE: "fc198205d7b1e1bf3554f733af30323ab681a8aaee9749515046ce0a86fa00ca",
    TRANSPORT: "a6208fefd9d8fc005488164bad4d7c0f00258ecfe6434c9def809aa65f100355",
    SQUARE: "d628ad7c1c275e629e98be22da1637a9ac89e9238564ee8bf0af5009b3821333",
}


def exact(x):
    return np.exp((-1 if x.shape[1] == 2 else 1) * x.sum(axis=1))


def conductivity(x):
    if x.shape[1] == 2:
        a, b = x.T
        # The executable statement uses y + 1, not the header's y + 2.
        return np.array([[2 + a, a], [a, 1 + b]]).transpose(2, 0, 1)
    a, b, c = x.T
    return np.array([[1 + a, c, b], [c, 1 + b, a], [b, a, 1 + c]]).transpose(2, 0, 1)


def source(x):
    if x.shape[1] == 2:
        return (3 * x[:, 0] + x[:, 1]) * exact(x)
    return (6 + 3 * x.sum(axis=1)) * exact(x)


def velocity(x):
    return np.repeat(1 + x.sum(axis=1, keepdims=True), 3, axis=1)


def boundary_3d(x, n, *, transport):
    # FACE: f1 (bottom) MIXT, f2 (top) TIMP, all remaining faces QIMP.
    top, bottom = np.isclose(x[:, 2], 1.0), np.isclose(x[:, 2], 0.0)
    kind = np.where(top, "temperature", np.where(bottom, "robin", "flux"))
    alpha = -(1 + x.sum(axis=1)) * n.sum(axis=1)
    q = alpha * exact(x)
    value = np.where(top, exact(x), q)
    if transport:
        # PAR2=0, QLIM=q. Use the flux form of the degenerate mixed law.
        kind[bottom] = "flux"
        coef = np.zeros(len(x))
    else:
        value[bottom] = 0.0
        coef = np.where(bottom, alpha, 0.0)
    return kind, value, coef


def boundary_2d(x, n, *, level, literal):
    a, b = x.T
    # Exactly one face nearest (0,0) on each of the two edges, at each level.
    dirichlet = np.isclose(a, 0.0) & (b < 1 / (5 * 2**level))
    neumann = np.isclose(b, 0.0) & (a < 1 / (2 * 2**level))
    kind = np.where(dirichlet, "temperature", np.where(neumann, "flux", "robin"))
    alpha = (2 + 2 * a) * n[:, 0] + (1 + a + b) * n[:, 1]
    # Lines 279-295 assign alpha itself, without exp(-x-y), on pdir1.
    imposed_flux = alpha if literal else alpha * exact(x)
    value = np.where(dirichlet, exact(x), np.where(neumann, imposed_flux, 0.0))
    coef = np.where(kind == "robin", alpha, 0.0)
    return kind, value, coef


def data(name, level, *, literal=True, triangles=False):
    if name == SQUARE:
        points, cells = graded_square()
        for _ in range(level):
            points, cells = _quarters(points, cells)
        if triangles:
            cells = np.vstack((cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]))

        def boundary(x, n):
            return boundary_2d(x, n, level=level, literal=literal)
    elif name in (CUBE, TRANSPORT):
        points, cells = cube(2 * (level + 1))

        def boundary(x, n):
            return boundary_3d(x, n, transport=name == TRANSPORT)
    else:
        raise ValueError(name)
    kwargs = dict(conductivity=conductivity, source=source, boundary=boundary)
    if name == TRANSPORT:
        kwargs.update(velocity=velocity, source=lambda x: np.zeros(len(x)))
    return points, cells, kwargs


def measure(points, cells):
    x = points[cells]
    d = points.shape[1]
    if x.shape[1] == d + 1:
        volumes = np.linalg.det(x[:, 1:] - x[:, :1]) / factorial(d)
    else:
        edges = np.roll(x, -1, axis=1) - x
        cross = np.linalg.det(np.stack((edges, np.roll(edges, -1, axis=1)), axis=-1))
        if np.any(cross <= 0):
            raise ValueError("Non-convex control volume")
        volumes = np.linalg.det(np.stack((x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=-1)) / 2
    if np.any(volumes <= 0) or not np.isclose(sum(volumes), 1.0, atol=2.0e-12, rtol=0):
        raise ValueError("Unexpected orientation or volume")
    return x.mean(axis=1), volumes


def metrics(points, cells, response):
    centers, vol = measure(points, cells)
    d = points.shape[1]
    expected = exact(centers)
    values, delta = np.asarray(response.values), np.asarray(response.correction)
    if (
        values.shape != expected.shape
        or delta.shape != expected.shape
        or not np.isfinite(values).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected two finite vectors of cell length.")
    err = values - expected
    if d == 2:
        l2 = np.sqrt(np.dot(err**2, vol) / vol.sum())
        linf = np.max(abs(err))
    else:
        l2 = np.linalg.norm(err) / np.linalg.norm(expected)
        linf = np.max(abs(err)) / np.max(abs(expected))
    return dict(
        cells=len(cells),
        points=len(points),
        h=float(np.mean(vol) ** (1 / d)),
        L2=float(l2),
        Linf=float(linf),
        correction=float(np.max(abs(delta))),
    )


def verdict(name, results):
    target = 4.0e-3 if name == SQUARE else 1.0e-2
    h = np.array([r["h"] for r in results])
    errors = np.array([r["L2"] for r in results])
    if (
        not np.all(np.diff(h) < 0)
        or not np.all(np.isfinite(errors))
        or np.any(errors <= 0)
        or len(results) != (2 if name == SQUARE else 4)
    ):
        raise ValueError("Require the full positive log-log sequence; no points omitted.")
    order = pomi_order(h, errors)
    gates = dict(
        order=bool(int(order + 0.5) == 2),
        finest=bool(errors[-1] < target),
        correction=all(r["correction"] <= 1.0e-5 for r in results),
    )
    return dict(order=float(order), finest_limit=target, checks=gates, passed=all(gates.values()))


def run(name, *, solve, literal=True, triangles=False):
    levels = range(2) if name == SQUARE else range(1, 5)
    results = []
    for level in levels:
        points, cells, kwargs = data(name, level, literal=literal, triangles=triangles)
        results.append(metrics(points, cells, solve(points, cells, **kwargs)))
    return dict(
        deck=name,
        deck_sha256=DIGESTS[name],
        literal=literal,
        alternative_mesh=("Gmsh split tri" if triangles else "Gmsh quad")
        if name == SQUARE
        else "Freudenthal tetrahedra",
        levels=results,
        **verdict(name, results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deck", choices=DECKS)
    parser.add_argument("--triangles", action="store_true")
    parser.add_argument("--consistent-flux", action="store_true")
    args = parser.parse_args()
    if args.deck != SQUARE and (args.triangles or args.consistent_flux):
        parser.error("Alternate controls are two-dimensional only.")
    from agentfem.finite_volume import solve_mpfa

    trial = run(
        args.deck, solve=solve_mpfa, literal=not args.consistent_flux, triangles=args.triangles
    )
    print(json.dumps(trial, indent=2, allow_nan=False))
    raise SystemExit(0 if trial["passed"] else 3)
