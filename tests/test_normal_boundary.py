# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from agentfem import fracture


def _boundary(**options):
    defaults = dict(
        coordinates=[[0, 0], [2, 0], [5, 0]],
        block_dofs=[2, 0, 3],
        normal=[0, 1],
        law=fracture.ExponentialNormalLaw(peak_traction=7, peak_opening=0.1),
    )
    return fracture.P1NormalBoundary(**(defaults | options))


def test_signed_traction_reversible_and_peak_is_a_material_parameter():
    law = fracture.ExponentialNormalLaw(peak_traction=13, peak_opening=4)
    np.testing.assert_allclose(
        law.traction([0, 4, 8, 4, -4]), [0, 13, 26/np.e, 13, -13*np.e**2]
    )
    assert law.traction(4) == 13
    for k in (0, -1, np.inf, np.nan, True):
        with pytest.raises(ValueError):
            fracture.ExponentialNormalLaw(peak_traction=k, peak_opening=1)
        with pytest.raises(ValueError):
            fracture.ExponentialNormalLaw(peak_traction=1, peak_opening=k)


def test_reference_thickness_precrack_and_component_map():
    # Only the three-unit segment is bonded. Left/right receive T*L*h/2.
    b = _boundary(start=1, thickness=0.5, path_coordinate=[2, 4, 7], quadrature_order=4)
    u = np.array([8, .1, 9, 0, 2, .3, 1, .1])
    f = np.ones_like(u)
    gp = b.add_to_vector(f, u)
    np.testing.assert_allclose(gp, np.full((1, 4), .1))
    np.testing.assert_allclose(f-1, [0, 5.25, 0, 0, 0, 0, 0, 5.25])
    np.testing.assert_allclose(b.sample(u), [[.2, .1], [0, 7]])
    np.testing.assert_array_equal(b.stations, [2, 4, 7])
    np.testing.assert_allclose(b.trace.weights.sum(), 1.5)
    assert b.summary()["active_segments"] == 1
    assert b.summary()["law"]["peak_traction"] == 7


def test_reference_rotation_and_gauss_convergence():
    # Affine gap delta(xi)=peak_opening*xi on 0 <= xi <= 1.
    # Integrate xi*exp(1-xi) against the two linear basis functions exactly.
    n = np.array([-4., 3.])/5
    u = np.r_[0., 0., .1*n]
    exact = 7*5*np.outer([3-np.e, 2*np.e-5], n).ravel()
    errors = []
    for order in (1, 2, 4, 8):
        b = _boundary(coordinates=[[0, 0], [3, 4]], normal=n, block_dofs=[0, 1],
                      quadrature_order=order)
        f = np.zeros_like(u)
        b.add_to_vector(f, u)
        errors.append(np.linalg.norm(exact-f))
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[-1] < 1e-12
    assert errors[0] > 1


def test_bent_trace_accumulates_two_normal_directions_and_accepts_other_laws():
    class Spring:
        peak_opening = 1.

        def traction_at_ratio(self, z):
            return 2*z

    b = _boundary(coordinates=[[0, 0], [0, 3], [2, 3]], normal=[[1, 0], [0, -1]], law=Spring())
    u = np.tile([1.0, 3.0], 4)
    f = np.zeros_like(u)
    b.add_to_vector(f, u)
    np.testing.assert_allclose(f, [3, 6, 0, 0, 3, 0, 0, 6])
    np.testing.assert_allclose(b.stations, [0, 3, 5])
    np.testing.assert_allclose(b.sample(u), [[1, -3], [2, -6]])


def test_invalid_boundary_or_failed_trial_never_adds_partial_force():
    for option in (
        dict(start=-1), dict(start=2), dict(quadrature_order=0),
        dict(normal=[1, 0]), dict(normal=[0, .5]), dict(thickness=np.inf),
        dict(block_dofs=[2, 0, 2]), dict(path_coordinate=[1., 0., 3.]),
        dict(coordinates=[[0, 0], [0, 0], [1, 0]]),
    ):
        with pytest.raises(ValueError):
            _boundary(**option)
    b = _boundary()
    f = np.ones(8)
    for x in (np.nan, -1000.):
        u = np.zeros(8)
        u[-1] = x
        with pytest.raises((ValueError, FloatingPointError)):
            b.add_to_vector(f, u)
    with pytest.raises(ValueError):
        b.add_to_vector(f, f)
    with pytest.raises(ValueError):
        b.add_to_vector(f[:6], np.zeros(6))
    np.testing.assert_array_equal(f, np.ones(8))


def test_discrete_event_is_not_a_continuous_front_or_material_damage():
    a = fracture.SegmentArrival([2, 5, 8, 10], threshold=4.)
    assert a.farthest == a.connected == 2
    a.begin([[2, 4], [0, 0], [5, 3]], step=1)
    assert a.connected == a.farthest == 2
    a.rollback()
    a.update([[0, 1], [2, 3], [4, 3]], step=1)
    assert a.connected == 2 and a.farthest == 10
    a.update([4, 3, 0], step=3)
    assert a.connected == 5 and a.farthest == 10
    a.begin([4, 4, 4], step=4)
    with pytest.raises(ValueError):
        a.begin([4, np.nan, 4], step=4)
    with pytest.raises(RuntimeError):
        a.commit()
    a.update([0, 0, 0], step=4)
    np.testing.assert_array_equal(a.first_step, [3, -1, 1])
    a.update([0, 6, 0], step=6)
    assert a.connected == a.farthest == 10
    np.testing.assert_array_equal(a.first_step, [3, 6, 1])


def test_reject_nonphysical_or_malformed_observations():
    for threshold in (-1, 0, np.nan, np.inf):
        with pytest.raises(ValueError):
            fracture.SegmentArrival([0, 1], threshold=threshold)
    a = fracture.SegmentArrival([0, 1], threshold=1)
    a.update([0], step=1)
    for values, step in (([2], 0), ([2], 1), ([2], 1.2), ([np.inf], 2),
                         ([], 2), ([[1], [2]], 2), ([[[1]]], 2)):
        with pytest.raises(ValueError):
            a.update(values, step=step)
    np.testing.assert_array_equal(a.first_step, [-1])
