# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent exact modes of two springs sharing one inertial node."""
import numpy as np
import pytest

from agentfem.time._regional_explicit import interior_cells, interface_balance, regional_events


def clock(n, m, t=1.):
    return regional_events(t, fine_steps=n, coarse_steps=m, fine_limit=1., coarse_limit=1.)


def test_clocks_merge_once_and_integrate_constant_force():
    events = list(clock(3, 2))
    assert [e.tick for e in events] == [0, 2, 3, 4, 6]
    assert sum(e.drift for e in events) == pytest.approx(1)
    for key in ("fine_weight", "coarse_weight"):
        assert sum(getattr(e, key) for e in events) == pytest.approx(1)
        assert sum(getattr(e, key) * e.tick/e.ticks for e in events) == pytest.approx(.5)
    with pytest.raises(ValueError, match="ceiling"):
        regional_events(3.e-6, fine_steps=3, coarse_steps=2,
                        fine_limit=1.e-6, coarse_limit=1.e-6)
    for n,m in ((True,1), (1,2), (2,0), (2.,1)):
        with pytest.raises(ValueError):
            clock(n,m)


def test_opposing_prestresses_do_not_move_the_shared_node():
    fine, coarse = np.array([[1., -3.]]), np.array([[-1., 3.]])
    correction = interface_balance(fine, coarse)
    v = np.zeros_like(fine)
    for event in clock(3, 2):
        v -= event.fine_weight*fine + event.coarse_weight*coarse
        v += event.balance_weight*correction
        np.testing.assert_allclose(v, 0., atol=1.e-15)
    with pytest.raises(ValueError):
        interface_balance(fine, coarse[:, :1])
    with pytest.raises(ValueError):
        interface_balance(fine, coarse*np.nan)


def test_interface_balance_preserves_momentum_and_second_order_under_refinement():
    # Unit masses and springs, antisymmetric exact mode with frequency one.
    errors = []
    for n in (8, 16, 32):
        q = np.array([1., 0., -1.])
        v = np.zeros_like(q)
        for _ in range(n):
            offset = interface_balance([[q[1]-q[0]]], [[q[1]-q[2]]])[0, 0]
            for e in clock(3, 2, 1./n):
                q += e.drift*v
                a, b = np.diff(q)
                v[0] += e.fine_weight*a
                v[1] += e.coarse_weight*b - e.fine_weight*a + e.balance_weight*offset
                v[2] -= e.coarse_weight*b
            assert abs(v.sum()) < 1.e-13
        errors.append(np.linalg.norm(np.r_[q, v] - [np.cos(1.), 0., -np.cos(1.),
                                                    -np.sin(1.), 0., np.sin(1.)]))
    assert np.all(np.array(errors[:-1])/errors[1:] > 3.9)


def springs(q, v, n, m, duration):
    q, v = q.copy(), v.copy()
    for event in clock(n, m, duration):
        q += v * event.drift
        for i, weight in enumerate((event.fine_weight, event.coarse_weight)):
            impulse = weight * (q[i+1]-q[i])
            v[i] += impulse
            v[i+1] -= impulse
    return q, v


def test_shared_mass_exact_modes_convergence_momentum_and_restart():
    q0 = np.array([1., 0., -1.]) + .25*np.array([1., -2., 1.])
    v0 = np.full(3, .2)
    a, b = np.array([1., 0., -1.]), np.array([1., -2., 1.])*.25
    w = np.sqrt(3.)
    t = 2.
    ref = np.r_[a*np.cos(t)+b*np.cos(w*t)+t*v0,
                -a*np.sin(t)-b*w*np.sin(w*t)+v0]
    errors = []
    for n in (10,20,40):
        q, v = springs(q0, v0, 3*n, 2*n, t)
        errors.append(np.linalg.norm(np.r_[q,v] - ref))
        assert abs(v.sum()-v0.sum()) < 1.e-13
        assert abs((v@v+np.diff(q)@np.diff(q))-(v0@v0+np.diff(q0)@np.diff(q0))) < 1./n**2
        mid = springs(q0, v0, 3*n//2, n, t/2)
        np.testing.assert_allclose(springs(*mid, 3*n//2, n, t/2), (q,v), atol=1.e-13, rtol=0.)
    assert np.all(np.array(errors[:-1])/errors[1:] > 3.9)


def test_shared_node_buffer_does_not_cross_disconnected_parts():
    cells = np.array([[0,1], [1,2], [2,3], [3,4], [5,6], [6,7]])
    protected = np.arange(8)==0
    eligible = np.arange(6)!=3
    for rings, mask in enumerate(([0,1,1,0,1,1], [0,0,0,0,1,1])):
        np.testing.assert_array_equal(
            interior_cells(cells, protected_nodes=protected, eligible_cells=eligible, rings=rings), mask)
    with pytest.raises(ValueError):
        interior_cells(cells-1, protected_nodes=protected, eligible_cells=eligible)


def test_screen_needs_every_node_and_excludes_the_interface_buffer():
    from agentfem.time._regional_explicit import screen_regions
    cells = np.array([[0,1], [1,2], [2,3], [3,4], [4,5]])
    limits = np.array([3., 3., 3., 3., 1.6, 1.])
    report = screen_regions(limits, cells, np.arange(6)==0, 1.)
    assert report["candidates"] == [
        {"target_increment": 1.5, "cells_with_row_headroom": 4, "interior_cells": 1},
        {"target_increment": 2., "cells_with_row_headroom": 3, "interior_cells": 0},
    ]
