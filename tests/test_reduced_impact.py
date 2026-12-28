# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent small controls for the generalized link and radial impact laws."""

import numpy as np
import pytest

from agentfem.dynamics import UnilateralStop, generalized_response
from agentfem.time.radial_impact import RadialStop, radial_response


def test_fu_vector_constant_acceleration_and_harmonic_response():
    h = generalized_response(
        method="fu_de_vogelaere",
        dt=0.01,
        steps=(7, 43),
        mass=[2.0, 3.0],
        stiffness=[0.0, 12.0],
        force=[4.0, 0.0],
        initial_velocity=[-2.0, 2.0],
        initial_position=[3.0, 1.0],
    )
    assert h.block_ends == (7, 50)
    t = h.times
    np.testing.assert_allclose(h.displacement[:, 0], 3 - 2 * t + t * t, atol=1e-14)
    np.testing.assert_allclose(
        h.displacement[:, 1], np.cos(2 * t) + np.sin(2 * t), atol=1e-7
    )
    np.testing.assert_allclose(
        h.velocity[:, 1], 2 * (np.cos(2 * t) - np.sin(2 * t)), atol=1e-7
    )
    assert h.normal_force.shape == (51, 0)


@pytest.mark.parametrize("method", ["fu_de_vogelaere", "newmark_link_release"])
def test_midpoint_closure_release_and_block_continuity(method):
    # Attached to a stationary stop at x=0: harmonic compression, then
    # constant free-flight velocity. Starting at x=0 prevents preload.
    opts = dict(
        mass=2.0,
        force=0.0,
        initial_velocity=2.0,
        dt=0.01,
        method=method,
        stops=[UnilateralStop(normal=1.0, stiffness=8.0)],
    )
    h = generalized_response(**opts, steps=(15, 165))
    full = generalized_response(**opts, steps=180)
    np.testing.assert_array_equal(h.displacement, full.displacement)
    assert h.velocity[-1, 0] == pytest.approx(-2.0, abs=0.001)
    assert h.normal_force[-1, 0] == 0.0
    assert max(h.normal_force[:, 0]) == pytest.approx(8.0, abs=0.003)
    bad = UnilateralStop(normal=1.0, stiffness=8.0, yield_force=2.0)
    with pytest.raises(ValueError, match="elastic"):
        generalized_response(**(opts | dict(stops=[bad], steps=1)))
    with pytest.raises(ValueError, match="force"):
        generalized_response(
            **(opts | dict(steps=2, force=lambda t: np.nan if t == 0.005 else 1.0))
        )


def test_newmark_link_first_predictor_and_simpson_impulse():
    # One step, still closed: old acceleration omits the stop; equilibrium
    # at t=h uses the full elastic reaction.
    h = 0.1
    result = generalized_response(
        method="newmark_link_release",
        mass=2.0,
        stiffness=4.0,
        force=0.0,
        dt=h,
        steps=1,
        initial_position=1.0,
        stops=[UnilateralStop(normal=1.0, stiffness=8.0)],
    )
    x1 = (1 - h * h * 2 / 4) / (1 + h * h * 6 / 4)
    assert result.displacement[1, 0] == pytest.approx(x1)
    assert result.velocity[1, 0] == pytest.approx(-h * (5 * (1 + x1) / 2 + x1))
    assert result.acceleration[0, 0] == pytest.approx(-2.0)


def test_radial_free_motion_from_centre_has_no_force():
    h = radial_response(
        stop=RadialStop(radius=1.0, stiffness=50.0, friction=0.2),
        masses=(3.0, 1.0),
        offset=(0.0, 0.0),
        point_velocity=(0.5, 1.0),
        dt=0.1,
        steps=5,
        method="newmark",
    )
    np.testing.assert_allclose(h.displacement, h.times[:, None] * [0, 0, 0.5, 1.0])
    np.testing.assert_array_equal(h.normal_force, 0)


def test_polygon_corner_and_smooth_regularized_friction():
    s = RadialStop(radius=1.0, facets=4, stiffness=10.0, friction=0.5, slip_speed=2.0)
    n, gap = s._frame(np.array([1.1, 0.0]))
    np.testing.assert_allclose(n, [1.0, 0.0], atol=1e-12)
    assert gap == pytest.approx(0.1 / np.sqrt(2.0))
    smooth = RadialStop(radius=1.0, stiffness=10.0, friction=0.5, slip_speed=2.0)
    for speed, expected in [(1.0, 0.375), (-3.0, -0.5), (0.0, 0.0)]:
        f, fn, ft, ratio = smooth._trial(np.array([1.1, 0.0]), np.array([0.0, speed]))
        np.testing.assert_allclose(f, [1.0, expected], atol=1e-12)
        assert ft * speed >= 0 and abs(ratio) <= 1


@pytest.mark.parametrize("method", ["central_difference", "newmark"])
def test_unequal_masses_impact_and_galilean_translation(method):
    # Normal impact between two translating masses. At separation,
    # velocities match a perfectly elastic 1D collision as dt -> 0.
    opts = dict(
        stop=RadialStop(radius=0.5, stiffness=200.0),
        masses=(3.0, 1.0),
        offset=(0.42, 0.0),
        point_velocity=(1.2, 0.4),
        wall_velocity=(0.2, 0.4),
        dt=0.001,
        steps=310,
        method=method,
    )
    h = radial_response(**opts)
    assert h.normal_force.max() > 0 and h.normal_force[-1] == 0.0
    np.testing.assert_allclose(h.velocity[-1], [0.7, 0.4, -0.3, 0.4], atol=2e-4)
    np.testing.assert_allclose(
        3 * h.displacement[:, :2] + h.displacement[:, 2:],
        h.times[:, None] * [1.8, 1.6],
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"stop": RadialStop(radius=1.0, stiffness=1.0, facets=6)},
        {"orientation_axis": 2},
        {"orientation_axis": 0, "method": "central_difference"},
        {"masses": (1.0, 0.0)},
        {"dt": np.nan},
        {"point_velocity": [np.inf, 0.0]},
        {"offset": [2.0, 0.0]},
    ],
)
def test_invalid_contact_rejected(change):
    opts = dict(
        stop=RadialStop(radius=1.0, stiffness=10.0),
        masses=(1.0, 1.0),
        offset=(0.0, 0.0),
        point_velocity=(1.0, 0.0),
        dt=0.01,
        steps=10,
        method="newmark",
    )
    with pytest.raises(ValueError):
        radial_response(**(opts | change))
