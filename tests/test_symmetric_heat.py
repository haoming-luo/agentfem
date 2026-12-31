# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent residual assembly in physical coordinates, without elimination."""

import math

import numpy as np
import pytest

from validation.portability import verify_symmetric_heat as verify
from agentfem.finite_volume import solve_symmetric as solve


def reference(p, cells, k, source, boundary):
    """Dense uncondensed balance over all cell temperatures and local traces.

    Directly solve d differences for the corner gradient. Compute physical
    face normals by rotating tangents or crossing edges, independently of
    the barycentric implementation under test.
    """
    dim = p.shape[1]
    n = len(cells)
    faces = sorted({tuple(sorted(set(c) - {v})) for c in cells for v in c})
    size = n + len(faces) * dim
    mat = np.zeros((size, size))
    rhs = np.zeros(size)
    basis = np.eye(size)
    fluxes = np.zeros((n, dim + 1, size))
    exterior = {}
    for cell, nodes in enumerate(cells):
        x = p[nodes]
        center = x.mean(axis=0)
        volume = abs(np.linalg.det(x[1:] - x[0])) / math.factorial(dim)
        rhs[cell] = -source[cell] * volume
        mids = []
        vectors = []
        identifiers = []
        for j, v in enumerate(nodes):
            face = tuple(sorted(set(nodes) - {v}))
            y = p[list(face)]
            mid = y.mean(axis=0)
            if dim == 2:
                dx, dy = y[1] - y[0]
                area = np.array([dy, -dx])
            else:
                area = np.cross(y[1] - y[0], y[2] - y[0]) / 2
            if area @ (mid - center) < 0:
                area = -area
            if face in exterior:
                del exterior[face]
            else:
                exterior[face] = (mid, area)
            mids.append(mid)
            vectors.append(area)
            identifiers.append(face)
        for i, vertex in enumerate(nodes):
            neighbors = [j for j in range(dim + 1) if j != i]
            slots = [
                n + dim * faces.index(identifiers[j]) + identifiers[j].index(vertex) for j in neighbors
            ]
            positions = (x[i] + dim * np.asarray(mids)[neighbors]) / (dim + 1)
            gradient = np.linalg.solve(positions - center, basis[slots] - basis[cell])
            for j, slot in zip(neighbors, slots, strict=True):
                outward = -(vectors[j] @ k[cell] @ gradient) / dim
                fluxes[cell, j] += outward
                mat[cell] += outward
                mat[slot] += outward

    for face, (mid, area) in exterior.items():
        normal = area / np.linalg.norm(area)
        kind, value = boundary(mid[None, :], normal[None, :])
        for j, v in enumerate(face):
            row = n + dim * faces.index(face) + j
            if kind[0] == "temperature":
                mat[row] = basis[row]
                if dim == 2:
                    _, end = boundary(p[list(face)], np.repeat(normal[None, :], 2, axis=0))
                    rhs[row] = (2 * end[j] + end[1 - j]) / 3
                else:
                    rhs[row] = value[0]
            else:
                rhs[row] = value[0] * np.linalg.norm(area) / dim
    y = np.linalg.solve(mat, rhs)
    return y[:n], y[n:].reshape(-1, dim), fluxes @ y


@pytest.mark.parametrize("dim", [2, 3])
def test_dense_uncondensed_reference(dim):
    points = np.vstack((np.zeros(dim), np.eye(dim), np.arange(1, dim + 1) * 0.1))
    points[:, 0] += 0.3 * points[:, 1]
    cells = np.array([np.delete(np.arange(dim + 2), i) for i in range(dim + 1)])
    k = np.array([(i + 1) * np.eye(dim) + 0.3 for i in range(len(cells))])
    source = np.linspace(-2.0, 1.0, len(cells))

    def bc(x, n):
        return np.where(n[:, 0] < -0.4, "temperature", "flux"), 1 + x[:, 1] ** 2

    base = solve(points, cells, conductivity=k, source=source, boundary=bc)
    temp, traces, rates = reference(points, cells, k, source, bc)
    np.testing.assert_allclose(base.values, temp, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(base.trace, traces, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(base.outward_heat, rates, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(base.subface_defect, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(base.residual, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(base.correction, 0.0, atol=1.0e-12)
    permuted = solve(points, cells[::-1, ::-1], conductivity=k[::-1], source=source[::-1], boundary=bc)
    np.testing.assert_allclose(permuted.values[::-1], temp, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(permuted.outward_heat[::-1, ::-1], rates, rtol=1.0e-12, atol=1.0e-12)


def test_oblique_anisotropic_affine_patch():
    points, cells = verify.square()
    transform = np.array([[2.0, -0.5], [-0.3, 1.0]])
    points = points @ transform
    gradient = np.array([0.8, -0.3])
    conductivity = np.array([[2.0, 0.6], [0.6, 3.0]])
    heat_flux = -conductivity @ gradient

    def bc(x, n):
        fixed = n[:, 0] < -0.7
        return np.where(fixed, "temperature", "flux"), np.where(
            fixed, x @ gradient + 1.0, n @ heat_flux
        )

    r = solve(points, cells, conductivity=conductivity, source=0.0, boundary=bc)
    np.testing.assert_allclose(r.values, r.centers @ gradient + 1.0, atol=2.0e-13, rtol=0.0)
    for j in range(3):
        faces = points[r.faces[r.cell_faces[:, j]]]
        edge = faces[:, 1] - faces[:, 0]
        area = np.column_stack((edge[:, 1], -edge[:, 0]))
        sense = np.sign(np.sum(area * (faces[:, 0] - r.centers), axis=1))
        np.testing.assert_allclose(
            r.outward_heat[:, j], sense * (area @ heat_flux), atol=2.0e-13, rtol=0.0
        )


def test_multi_point_not_two_point():
    # Couplings beyond face neighbours are present in the condensed
    # operator, before solving the temperature system.
    from unittest.mock import patch

    from agentfem.finite_volume import _multipoint as vfsym

    p, c = verify.square()
    with patch.object(vfsym, "factorize", wraps=vfsym.factorize) as factor:
        solve(
            p,
            c,
            conductivity=[[3.0, 1.0], [1.0, 2.0]],
            source=1.0,
            boundary=lambda x, n: ("temperature", 0.0),
        )
    matrix = factor.call_args.args[0].toarray()
    np.testing.assert_allclose(matrix.T, matrix, atol=1.0e-12, rtol=0.0)
    assert np.linalg.eigvalsh(matrix).min() > 0
    common = np.array([[len(set(a) & set(b)) for a in c] for b in c])
    assert np.max(abs(matrix[common == 1])) > 1.0e-6
    assert not np.any(matrix[common == 0])


@pytest.mark.parametrize("mat", [0, np.nan, [[1.0, 2.0], [2.0, 1.0]], [[2.0, 1.0], [0.0, 2.0]]])
def test_invalid_conductivity(mat):
    with pytest.raises(ValueError):
        solve(
            *verify.square(), conductivity=mat, source=0.0, boundary=lambda x, n: ("temperature", 0.0)
        )


def test_missing_or_unanchored_boundary():
    p = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    c = np.arange(3).reshape(1, 3)
    with pytest.raises(ValueError, match="every connected component"):
        solve(
            np.vstack((p, p + 2)),
            np.vstack((c, c + 3)),
            conductivity=1,
            source=0.0,
            boundary=lambda x, n: (np.where(x[:, 0] < 1.5, "temperature", "flux"), 0.0),
        )
    with pytest.raises(ValueError, match="boundary corners"):
        solve(
            p,
            c,
            conductivity=1,
            source=0.0,
            boundary=lambda x, n: (np.where(x[:, 0] < 1.0, "temperature", "flux"), 0.0),
        )
    with pytest.raises(ValueError, match="temperature or flux"):
        solve(p, c, conductivity=1, source=0.0, boundary=lambda x, n: ("other", 0.0))
    with pytest.raises(ValueError, match="Degenerate"):
        solve(p, [[0, 0, 2]], conductivity=1, source=0.0, boundary=lambda x, n: ("temperature", 0.0))
    with pytest.raises(ValueError, match="Overlapping"):
        solve(
            p,
            np.vstack((c, c)),
            conductivity=1,
            source=0.0,
            boundary=lambda x, n: ("temperature", 0.0),
        )
    with pytest.raises(ValueError, match="TRI3 or TET4"):
        solve(
            np.zeros((8, 3)),
            [list(range(8))],
            conductivity=1,
            source=0.0,
            boundary=lambda x, n: ("temperature", 0.0),
        )


def test_plane_manufactured_solution():
    coarse = verify.square()
    fine = verify.bisect(*coarse)
    report = verify.assess([verify.plane(*coarse), verify.plane(*fine)], 0.004)
    assert report["order_ok"] and report["precision_ok"] and report["correction_ok"]
    wrong = verify.plane(*fine, flux_sign=-1)
    assert wrong["second_update"] <= 1.0e-5 and wrong["error"] >= 0.004


def test_box_manufactured_solution():
    rows = [verify.solid(*verify.box(n)) for n in range(2, 13, 2)]
    assert [r["cells"] for r in rows] == [6 * n**3 for n in range(2, 13, 2)]
    report = verify.assess(rows, 0.016605)
    assert report["order_ok"] and report["precision_ok"] and report["correction_ok"]
    wrong = verify.solid(*verify.box(4), source_sign=-1)
    assert wrong["second_update"] <= 1.0e-5 and wrong["error"] > 1
