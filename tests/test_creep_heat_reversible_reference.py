# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent reference preparation; not a coupled-solver acceptance claim."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp


YOUNG = 2.e11
CAPACITY = 4.e6
EXPANSION = 1.e-5


def relaxation_reference(times, *, sign=1., fraction=.9, alpha=EXPANSION,
                         method="DOP853"):
    def rhs(time, state):
        stress, temperature = state
        creep_rate = 1.e-3*(stress/1.e8)**3
        temperature_rate = ((fraction*stress+alpha*YOUNG*temperature)*creep_rate
                            /(CAPACITY-YOUNG*alpha**2*temperature))
        stress_rate = -YOUNG*(creep_rate+alpha*temperature_rate)
        return stress_rate, temperature_rate
    solved = solve_ivp(rhs, (0., max(times)), (sign*1.e8, 400.), t_eval=times,
                       method=method, rtol=2.e-12, atol=(1.e-5, 1.e-11))
    assert solved.success, solved.message
    return solved.y


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("fraction", [0., .9, 1.])
def test_two_independent_integrators_agree(sign, fraction, record_property):
    times = np.linspace(0., 2., 257)
    explicit = relaxation_reference(times, sign=sign, fraction=fraction)
    implicit = relaxation_reference(times, sign=sign, fraction=fraction, method="Radau")
    np.testing.assert_allclose(explicit[0], implicit[0], rtol=2.e-10, atol=1.e-3)
    np.testing.assert_allclose(explicit[1], implicit[1], rtol=0., atol=1.e-8)
    assert np.all(explicit[1] > 0.)
    assert np.all(np.diff(abs(explicit[0])) < 0.)
    record_property("final_stress_pa", float(explicit[0,-1]))
    record_property("temperature_change_kelvin", float(explicit[1,-1]-400.))


@pytest.mark.parametrize("sign", [-1., 1.])
def test_zero_expansion_reference_recovers_analytic_relaxation(sign):
    times = np.linspace(0., 2., 257)
    stress, temperature = relaxation_reference(times, sign=sign, alpha=0.)
    exact = sign/np.sqrt(1.e-16+2.*YOUNG*1.e-3*times/1.e24)
    np.testing.assert_allclose(stress, exact, rtol=2.e-10, atol=1.e-3)
    np.testing.assert_allclose(temperature, 400.+.9*(1.e16-exact**2)/(2.*YOUNG*CAPACITY),
                               rtol=0., atol=1.e-8)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_zero_dissipation_reference_preserves_entropy(sign):
    stress, temperature = relaxation_reference(np.linspace(0., 2., 257),
                                               sign=sign, fraction=0.)
    # The rate law can evolve, but beta=0 admits no irreversible thermal source.
    np.testing.assert_allclose(CAPACITY*np.log(temperature/400.)+
                               EXPANSION*(stress-sign*1.e8), 0., atol=2.e-6, rtol=0.)


def test_constant_stress_and_capacity_admissibility_references():
    bulk = YOUNG/(3.*(1.-2.*.3))
    correction = 9.*bulk*EXPANSION**2*400.
    assert correction == pytest.approx(6.e4)
    assert 4.e4-correction < 0.  # Prior zero-expansion synthetic capacity is invalid here.
    assert CAPACITY-correction > 0.
    rise = .9*1.e8*1.e-3*2./CAPACITY
    assert rise == pytest.approx(.045)
    assert 1.e8/YOUNG+.002+EXPANSION*rise == pytest.approx(.00250045)
