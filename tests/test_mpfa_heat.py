# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Mesh-independent patch checks of MPFA; no case data or reference code."""

import numpy as np
import pytest

from agentfem.finite_volume import solve_mpfa


def quads():
    p = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [0.77, 1.18],
            [2.0, 1.0],
            [0.0, 2.0],
            [1.0, 2.0],
            [2.0, 2.0],
        ]
    )
    c = np.array([[0, 1, 4, 3], [4, 5, 2, 1], [3, 4, 7, 6], [4, 5, 8, 7]])
    return p, c


def triangles():
    p, c = quads()
    return p, np.vstack([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])


def tets():
    p = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.1, 0.9, 0.0], [0.3, 0.2, 1.2], [0.2, 0.2, -0.95]]
    )
    c = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    return p, c


def area_normals(points, faces, ids, centers):
    """Independent outward area vectors from physical face vertices."""
    x = points[faces[ids]]
    u = x[:, :, 1] - x[:, :, 0]
    if points.shape[1] == 3:
        a = np.cross(u, x[:, :, 2] - x[:, :, 0]) / 2
    else:
        a = np.stack((u[:, :, 1], -u[:, :, 0]), axis=2)
    return a * np.sign(np.sum(a * (x.mean(axis=2) - centers[:, None]), axis=2, keepdims=True))


@pytest.mark.parametrize("mesh", [quads, triangles, tets])
def test_affine_patch_mixed_anisotropy(mesh):
    x, c = mesh()
    d = x.shape[1]
    K = np.array([[2.0, 0.8, 0.3], [0.8, 1.7, -0.1], [0.3, -0.1, 2.4]])[:d, :d]
    g = np.array([0.3, -0.4, 0.9])[:d]
    q = -K @ g

    def boundary(p, n):
        kind = np.where(n[:, 0] < -0.3, "temperature", np.where(n[:, 1] > 0.3, "flux", "robin"))
        assert set(kind) == {"temperature", "flux", "robin"}
        T, flux, a = 2 + p @ g, n @ q, 3.7
        return (
            kind,
            np.where(kind == "temperature", T, np.where(kind == "flux", flux, a * T - flux)),
            a,
        )

    r = solve_mpfa(x, c, conductivity=K, source=0.0, boundary=boundary)
    centers = x[c].mean(axis=1)
    normals = area_normals(x, r.faces, r.cell_faces, centers)
    expected = 2 + x[r.faces].mean(axis=1) @ g
    np.testing.assert_allclose(
        r.trace, np.broadcast_to(expected[:, None], r.trace.shape), atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(r.values, 2 + centers @ g, atol=2e-13, rtol=0)
    np.testing.assert_allclose(r.outward_heat, normals @ q, atol=2e-13, rtol=0)
    for arr in (r.subface_defect, r.correction, r.residual):
        np.testing.assert_allclose(arr, 0, atol=2e-13, rtol=0)

    # A reversed normal flux still converges: the field, not the algebraic
    # correction, must detect the wrong physics.
    def reversed_flux(p, n):
        kind, value, a = boundary(p, n)
        return kind, np.where(kind == "flux", -value, value), a

    wrong = solve_mpfa(x, c, conductivity=K, source=0.0, boundary=reversed_flux)
    assert np.max(np.abs(wrong.correction)) < 2e-13
    assert np.max(np.abs(wrong.values - (2 + centers @ g))) > 1e-3


def test_centered_advection_and_conductive_flux_are_distinct():
    # T=x+2 on two equal squares, K=1, v=(.75,0). Left temperature;
    # right nonzero flux and top/bottom insulated. div(K grad T-vT)=-.75.
    x, c = quads()
    x[4] = [1.0, 1.0]
    c = c[:2]

    def boundary(p, n):
        fixed = n[:, 0] < 0
        return np.where(fixed, "temperature", "flux"), np.where(fixed, 2.0, -n[:, 0]), 0.0

    r = solve_mpfa(
        x,
        c,
        conductivity=1.0,
        source=-0.75,
        boundary=boundary,
        velocity=lambda p: np.tile([0.75, 0.0], (len(p), 1)),
    )
    np.testing.assert_allclose(r.values, [2.5, 3.5], rtol=0, atol=1e-13)
    normals = area_normals(x, r.faces, r.cell_faces, x[c].mean(axis=1))
    T = 2 + x[r.faces[r.cell_faces]].mean(axis=2)[:, :, 0]
    np.testing.assert_allclose(r.outward_transport, 0.75 * normals[:, :, 0] * T, atol=1e-13, rtol=0)
    np.testing.assert_allclose(r.outward_heat, -normals[:, :, 0], atol=1e-13, rtol=0)
    np.testing.assert_allclose(r.correction, 0.0, atol=1e-13)


def test_centered_transport_uses_cell_average_not_diffusive_trace():
    # Deliberately unequal conductivity: diffusion traces and averages differ.
    x, c = quads()
    x[4] = [1.0, 1.0]
    c = c[:2]
    r = solve_mpfa(
        x,
        c,
        conductivity=[1.0, 10.0],
        source=0.0,
        velocity=[1.0, 0.0],
        boundary=lambda p, n: ("temperature", 1.0 + p[:, 0], 0.0),
    )
    face = r.cell_faces[0, 1]
    assert abs(r.trace[face].mean() - r.values.mean()) > 1e-3
    np.testing.assert_allclose(r.outward_transport[0, 1], r.values.mean(), atol=1e-13)
    np.testing.assert_allclose(r.residual, 0.0, atol=1e-13)


@pytest.mark.parametrize("split", [False, True])
def test_unanchored_component_rejected(split):
    p, c = quads()
    if split:
        c = np.vstack([c, c + len(p)])
        p = np.vstack([p, p + [4.0, 0.0]])

    def boundary(x, n):
        return np.where((x[:, 0] < 3.0) & split, "temperature", "robin"), 0.0, 0.0

    with pytest.raises(ValueError, match="Each component"):
        solve_mpfa(p, c, conductivity=1.0, source=0.0, boundary=boundary)


@pytest.mark.parametrize(
    "width,k", [(0.1, 1.0), (0.3, 0.3), (1.0, 1.0e-8), (1.0, 1.0e8)]
)
def test_robin_cancellation_and_valid_negative_exchange(width, k):
    # T=1+ax. At x=L, -ka = -alpha*k/L*(1+aL) has no solution for alpha=1.
    points = np.array([[0, 0], [width, 0], [width, 1], [0, 1]])

    def solve(alpha):
        def boundary(x, n):
            left, right = n[:, 0] < 0, n[:, 0] > 0
            return (
                np.where(left, "temperature", np.where(right, "robin", "flux")),
                left.astype(float),
                np.where(right, -alpha * k / width, 0.0),
            )

        return solve_mpfa(
            points, [[0, 1, 2, 3]], conductivity=k, source=0.0, boundary=boundary
        )

    np.testing.assert_allclose(solve(0.5).values, [1.5], rtol=0, atol=2e-13)
    with pytest.raises(ValueError, match="(?i)singular"):
        solve(1.0)


def test_signed_robin_anchor_and_invalid_inputs():
    p, c = quads()
    r = solve_mpfa(p, c, conductivity=1.0, source=0.0, boundary=lambda x, n: ("robin", 3.0, 1.5))
    np.testing.assert_allclose(r.values, 2.0, rtol=0, atol=1.0e-13)
    for points, cells, k, kind in (
        (p, c[:, [0, 2, 1, 3]], 1, "flux"),
        (p, c, 0, "temperature"),
        (p, c, 2, "radiation"),
        (p, np.vstack((c, c)), 1, "temperature"),
    ):
        with pytest.raises(ValueError):
            solve_mpfa(
                points,
                cells,
                conductivity=k,
                source=0.0,
                boundary=lambda x, n, k=kind: (k, 2.0, 0.0),
            )
