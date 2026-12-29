# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Curved-cell probes: exact image versus the hull of geometry nodes."""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, mesh, results


def _strip(offset):
    # (x, eta) -> (x, eta + offset(x)). Two layers share eta = 1/2.
    domain = mesh.mapped_grid(
        axes=(np.linspace(0., 8., 17), np.linspace(0., 1., 5)),
        mapping=lambda p: np.array([p[0], p[1] + offset(p[0])]),
        geometry_degree=2, cell_type="quadrilateral",
    )
    field = fields.temperature(domain, degree=2)
    # Continuous, but extending either cell's polynomial across the seam is wrong.
    field.value.interpolate(lambda p: 1. + abs(p[1] - offset(p[0]) - .5))
    return field


@pytest.mark.parametrize("padding", [0., .5])
def test_quadratic_strip_membership_and_layer(padding):
    field = _strip(lambda x: x**2)
    x = np.array([.25, 3.25, 7.25])
    eta = np.array([-.01, 0., .02, .5, .6875, 1., 1.01])
    points = [(s, s**2 + r) for s in x for r in eta]
    info = results.sample_points(field, points, padding=padding, missing="nan", return_info=True)
    expected = np.tile(eta, len(x))
    inside = (expected >= 0.) & (expected <= 1.)
    np.testing.assert_array_equal(info.located, inside)
    assert np.isnan(info.values[~inside]).all()
    np.testing.assert_allclose(info.values[inside], 1. + abs(expected[inside] - .5),
                               atol=5.e-12, rtol=0.)


def test_true_boundary_beyond_all_geometry_nodes_in_each_probe():
    # The highest nodal y is 15/16. The curved top reaches y = 1 at x = 1/4.
    field = _strip(lambda x: -(x - .25)**2)
    site = (.25, 1.)
    assert results.probe(field, at=site, padding=0.) == pytest.approx(1.5)
    step = SimpleNamespace(solution_real=field.value, state=SimpleNamespace(u=field.value))
    history = results.dynamic_history("U", at=site, dimension=2, variables=("U",))[0]
    assert history.evaluate_transient(step, 0.) == pytest.approx(1.5)
    response = results.harmonic_probe_response("T", lambda _: (field, field), at=site)
    assert response.sample(step) == pytest.approx(1.5 + 1.5j)
    with pytest.raises(ValueError, match="could not locate"):
        results.probe(field, at=(.25, 1.01), padding=.5)


def test_roundoff_at_translated_boundary_is_not_a_physical_buffer():
    def offset(x):
        return .93 * (x - .23)**2 + .07

    field = _strip(offset)
    field.space.mesh.geometry.x[:, :2] += 1.e6
    x = np.array([.025, .25, .8])
    edge = 1.e6 + np.column_stack((x, offset(x)))
    points = np.vstack((edge, edge - (0., 1.e-7)))
    info = results.sample_points(field, points, missing="nan", return_info=True, padding=.5)
    np.testing.assert_array_equal(info.located, [True] * 3 + [False] * 3)
    np.testing.assert_allclose(info.values[:3], 1.5, atol=1.e-8, rtol=0.)


def test_curved_triangle_needs_both_barycentric_domain_and_round_trip():
    # Basix P2 ordering, surface z = x² above x + y <= 1.
    x, y = np.array([(0., 0.), (1., 0.), (0., 1.), (.5, .5), (0., .5), (.5, 0.)]).T
    domain = mesh.from_arrays(
        cells=np.arange(6)[None], coordinates=np.column_stack((x, y, x**2)),
        cell_type="triangle", geometry_degree=2, comm=MPI.COMM_SELF,
    )
    t = fields.temperature(domain, degree=2)
    t.value.interpolate(lambda p: p[0] + 2 * p[1])
    probe = results.sample_points(
        t, [(.25, .75, .0625), (.25, .8, .0625), (.25, .5, .07)],
        missing="nan", return_info=True,
    )
    np.testing.assert_array_equal(probe.located, [True, False, False])
    assert probe.values[0] == pytest.approx(1.75)
