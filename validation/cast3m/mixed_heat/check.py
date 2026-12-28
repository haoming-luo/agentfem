# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent polynomial/rational moments for this straight-sided mesh only."""

import json
import sys
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from itertools import product
from math import factorial as fact

import numpy as np
from geometry import specimen

AXES = {
    "quad8": (1, 3),
    "pyramid13": (1, 3, 4),
    "tetra10": (1, 2, 3),
    "hexahedron20": (1, 3, 4),
    "wedge15": (1, 2, 3),
}


def basis(kind):
    # Terms x^i y^j z^k / (1-z)^r on the unit reference cell.
    all_powers = product(range(3), repeat=3)
    if kind in ("quad8", "hexahedron20"):
        return [
            (*p, 0)
            for p in all_powers
            if p.count(2) <= 1 and (kind != "quad8" or p[2] == 0)
        ]
    terms = [(*p, 0) for p in all_powers if sum(p) <= 2]
    if kind == "pyramid13":
        terms += [(1, 1, 0, 1), (2, 1, 0, 1), (1, 2, 0, 1)]
    if kind == "wedge15":
        terms += [(2, 0, 1, 0), (1, 1, 1, 0), (0, 2, 1, 0), (1, 0, 2, 0), (0, 1, 2, 0)]
    return terms


def moment(kind, a, b):
    i, j, k, r = (s + t for s, t in zip(a, b, strict=True))
    if kind == "pyramid13":
        # At z the base scales by 1-z in both directions.
        h = i + j + 2 - r
        return fact(k) * fact(h) / ((i + 1) * (j + 1) * fact(k + h + 1))
    if kind == "tetra10":
        return fact(i) * fact(j) * fact(k) / fact(i + j + k + 3)
    if kind == "wedge15":
        return fact(i) * fact(j) / (fact(i + j + 2) * (k + 1))
    return 1 / ((i + 1) * (j + 1) * (k + 1))


def derivative(p, d):
    if p[d]:
        index = list(p)
        index[d] -= 1
        yield p[d], tuple(index)
    if d == 2 and p[3]:
        yield p[3], (*p[:3], p[3] + 1)


@lru_cache(None)
def moments(kind):
    terms = basis(kind)
    dim = len(AXES[kind])
    mass = np.empty((len(terms), len(terms)))
    grad = np.empty((dim, dim, len(terms), len(terms)))
    for (i, a), (j, b) in product(enumerate(terms), repeat=2):
        mass[i, j] = moment(kind, a, b)
        for d, e in product(range(dim), repeat=2):
            grad[d, e, i, j] = sum(
                u * v * moment(kind, p, q)
                for u, p in derivative(a, d)
                for v, q in derivative(b, e)
            )
    return mass, grad


def forms(kind, points):
    dim = len(AXES[kind])
    points = points[:, :dim]
    J = (points[list(AXES[kind])] - points[0]).T
    det = np.linalg.det(J)
    if not det > 0:
        raise ValueError("invalid orientation")
    inv = np.linalg.inv(J)
    local = (points - points[0]) @ inv.T
    x, y = local.T[:2]
    z = local[:, 2] if dim == 3 else np.zeros(len(x))
    V = np.column_stack(
        [
            x**i * y**j * z**k / np.where(z == 1, 1.0, 1 - z) ** r
            for i, j, k, r in basis(kind)
        ]
    )
    C = np.linalg.inv(V)
    mass, grad = moments(kind)
    energy = np.einsum("ij,ijab->ab", inv @ inv.T, grad)
    return det * C.T @ mass @ C, det * C.T @ energy @ C


def operators(xyz, body, top):
    matrix = np.zeros((len(xyz), len(xyz)))
    source, surface = matrix.copy(), matrix.copy()
    upper = np.zeros(len(xyz))
    for kind, cells in (body | top).items():
        for cell in cells:
            m, k = forms(kind, xyz[cell])
            nodes = np.ix_(cell, cell)
            if kind == "quad8":
                surface[nodes] += m
            else:
                source[nodes] += m
                matrix[nodes] += 100 * k
                if xyz[cell, 2].min() >= 4.0:
                    upper[cell] += 100 * m.sum(axis=1)
    return matrix, source, surface, upper


def close(actual, expected, tol=1e-8):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0.0, equal_nan=False)


xyz, body, top = specimen()
x, y, z = xyz.T
K, mass, skin, upper = operators(xyz, body, top)
close([len(x), mass.sum(), skin.sum(), upper.sum()], [101, 24.0, 4.0, 800.0])
# The diagonal node belongs to the two tetrahedra, not the upper brick.
shared = (z >= 4.0) & ~((x == 0.5) & (y == 3.0) & (z == 4.0))
nodal = mass @ (100.0 * shared)
omitted = mass @ (100.0 * (z > 4.0))
close(
    [shared.sum(), nodal.sum(), z @ nodal, omitted.sum()],
    [41, 890.0, 4370.0, 2090.0 / 3.0],
)

runs = (
    (20.0, False, False, nodal, []),
    (40.0, False, False, nodal, []),
    (20.0, True, False, omitted, ["source_power", "source_top"]),
    (20.0, False, True, upper, ["source_power"]),
)
baseline = {}
for path, (flux, omit, cells, source, failures) in zip(
    map(Path, sys.argv[1:]), runs, strict=True
):
    result = json.loads(path.read_text())
    inputs = result["scientific_inputs"]["record"]
    for key, value in (
        ("flux", flux),
        ("omit_interface", omit),
        ("cell_source", cells),
    ):
        np.testing.assert_equal(inputs[key], value)
    for name, file in (("geometry", "geometry.py"), ("model", "case.py")):
        np.testing.assert_equal(
            inputs[name]["sha256"],
            sha256(Path(__file__).with_name(file).read_bytes()).hexdigest(),
        )
    np.testing.assert_equal(result["status"], "completed")
    report = result["verification"]
    np.testing.assert_equal(report["acceptable"], not failures)
    np.testing.assert_equal(
        sorted(c["name"] for c in report["claims"] if c["status"] != "passed"), failures
    )
    values = {record["name"]: record["value"] for record in result["quantity_records"]}
    for load in ("convection", "flux", "source"):
        field = np.loadtxt(path.with_name(load + ".csv"), delimiter=",", skiprows=1)
        np.testing.assert_array_equal(field[:, :3], xyz)
        T, R = field[:, 3:].T
        heat = {
            "flux": flux * skin.sum(axis=1),
            "convection": 15 * skin @ (200.0 - T),
            "source": source,
        }[load]
        close(T[z == 0], 10.0, 1e-12)
        close(R[z != 0], 0.0)
        error = K @ T - heat - R
        close(error, 0.0)
        close(-R.sum(), heat.sum())
        close(values[load + "_power"], heat.sum())
        probe = (x == float(load == "convection")) & (y == 4.0) & (z == 6.0)
        close(values[load + "_top"], T[probe].item(), 1e-10)
        if load != "source" or not failures:
            original = baseline.setdefault(load, T)
            close(
                T - 10.0,
                (original - 10.0) * (flux / 20.0 if load == "flux" else 1.0),
                1e-10,
            )
        print(
            path.parent.name,
            load,
            "probe [C]",
            T[probe].item(),
            "input [W]",
            heat.sum(),
            "max nodal error [W]",
            abs(error).max(),
        )
