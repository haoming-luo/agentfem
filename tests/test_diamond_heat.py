# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent affine, conservation, sign, and mesh controls."""

import numpy as np
import pytest

from agentfem.finite_volume import solve_diamond
from validation.portability import verify_diamond_heat as verify


@pytest.mark.parametrize(
    "grid",
    [
        verify.graded_square(),
        verify.cube(2),
        verify.sector(8, 3),
    ],
)
def test_physical_flux_and_translation(grid):
    p, cells = grid
    d = p.shape[1]
    gradient = np.arange(1.0, d + 1)
    shift = np.arange(d) * 9.0 + 17.0
    k = 3.5

    def boundary(x, normal):
        anchor = normal[:, 0] < -0.1
        return np.where(anchor, "temperature", "flux"), np.where(
            anchor, 2.0 + (x - shift) @ gradient, -k * normal @ gradient
        )

    result = solve_diamond(p + shift, cells, conductivity=k, source=0.0, boundary=boundary)
    np.testing.assert_allclose(
        result.values, 2.0 + p[cells].mean(axis=1) @ gradient, atol=1.0e-10, rtol=0.0
    )
    np.testing.assert_allclose(result.vertex_values, 2.0 + p @ gradient, atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(result.outward_heat.sum(axis=1), 0.0, atol=1.0e-11)


def test_disconnected_parts_keep_their_own_reconstruction():
    x = np.array([[i, j + 0.3 * i] for j in range(4) for i in range(4)])
    cells = np.array([[i, i + 1, i + 5, i + 4] for i in range(12) if i % 4 < 3])

    def wall(p, n):
        return np.where(
            p[:, 0] > 4, "temperature", np.where(p[:, 0] == 0, "vertex", "flux")
        ), 0.0

    data = dict(
        boundary=wall,
        conductivity=1.0,
        source=-1.0,
        vertex_temperatures=dict.fromkeys(range(0, 16, 4), 0.0),
    )
    separate = solve_diamond(x, cells, **data)
    both = solve_diamond(
        np.vstack([x, x + [6.0, 0.0]]), np.vstack([cells, cells + len(x)]), **data
    )
    for key in ("values", "vertex_values", "outward_heat"):
        expected = getattr(separate, key)
        np.testing.assert_allclose(
            getattr(both, key)[: len(expected)], expected, rtol=0, atol=2e-13
        )


def test_fixed_vertices_cannot_mask_a_prescribed_face_temperature():
    def wall(p, n):
        return np.where(
            n[:, 0] != 0, "vertex", np.where(n[:, 1] > 0, "temperature", "flux")
        ), np.maximum(n[:, 1], 0.0)

    with pytest.raises(ValueError, match="vertex or face"):
        solve_diamond(
            [[0, 0], [1, 0], [1, 1], [0, 1]],
            [[0, 1, 2, 3]],
            conductivity=1.0,
            source=0.0,
            boundary=wall,
            vertex_temperatures=dict.fromkeys(range(4), 0.0),
        )


def test_conservation_with_generation():
    p, cells = verify.graded_square()
    result = solve_diamond(
        p, cells, conductivity=6.0, source=-3.0, boundary=lambda x, n: ("temperature", 2.0)
    )
    np.testing.assert_allclose(result.outward_heat.sum(axis=1), 3.0 * result.volumes, atol=1.0e-12)
    face_ids = result.cell_faces.ravel()
    rate = np.bincount(face_ids, result.outward_heat.ravel())
    np.testing.assert_array_equal(rate[np.bincount(face_ids) == 2], 0.0)
    assert rate.sum() == pytest.approx(3.0)
    assert result.values.min() > 2.0


def test_unanchored_and_warped_mesh_rejected():
    p, cells = verify.sector(5, 3)
    with pytest.raises(ValueError, match="prescribed temperature"):
        solve_diamond(p, cells, conductivity=1.0, source=0.0, boundary=lambda x, n: ("flux", 0.0))
    p[-1, 2] += 0.1
    with pytest.raises(ValueError, match="planar faces"):
        solve_diamond(
            p, cells, conductivity=1.0, source=0.0, boundary=lambda x, n: ("temperature", 0.0)
        )


def test_unconnected_triangles_cannot_exchange_temperature_at_a_point():
    p = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    with pytest.raises(ValueError, match="must not share"):
        solve_diamond(
            p,
            [[0, 1, 2], [0, 3, 4]],
            conductivity=1.0,
            source=0.0,
            boundary=lambda x, n: ("temperature", np.where(x[:, 0] + x[:, 1] > 0, 1.0, 9.0)),
        )


def test_full_refinement_sequences():
    cases = verify.run()
    assert len(cases) == 5 and all(row["passed"] for row in cases.values())
    # A very bad intermediate mesh can inflate a fitted convergence order.
    for row in cases.values():
        assert np.all(np.diff([level["error"] for level in row["levels"]]) < 0.0)


def test_continuous_projection_not_point_regression():
    h = 10.0 ** (-np.arange(4.0))
    y = np.array([0.0, -1.0, -3.0, -5.0])
    assert verify.pomi_order(h, 10.0**y) == pytest.approx(47 / 27)
