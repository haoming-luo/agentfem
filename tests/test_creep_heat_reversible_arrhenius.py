# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Frozen independent thermoelastic/Arrhenius relaxation combination."""

import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from test_creep_heat_feedback import make_step


def reference(times, sign, method="DOP853"):
    def rhs(time, state):
        stress, temp = state
        rate = 1.e-3*np.exp(60000./8.31446261815324*(1./400.-1./temp))*(stress/1.e8)**3
        temp_rate = (.9*stress*rate+1.e-5*2.e11*temp*rate)/(1.e5-2.e11*1.e-10*temp)
        return [-2.e11*(rate+1.e-5*temp_rate), temp_rate]
    answer = solve_ivp(rhs, (0.,2.), [sign*1.e8,400.], method=method,
                       t_eval=times, rtol=1.e-11, atol=(1.e-5,1.e-10))
    assert answer.success, answer.message
    return answer.y


@pytest.mark.parametrize("sign", [-1.,1.])
def test_arrhenius_reversible_relaxation_refines(sign, record_property):
    errors = []
    for count in (64,128,256):
        times = np.linspace(0.,2.,count+1)
        expected = reference(times, sign)
        np.testing.assert_allclose(expected, reference(times,sign,"Radau"),
                                   rtol=1.e-9, atol=1.e-8)
        step = make_step(count, restrained=True, sign=sign, alpha=1.e-5,
            heat_capacity=1.e5, activation_energy=60000.,
            coupling_options={"heat_capacity_basis": "constant_stress"})
        measured = []
        for time in times[1:]:
            step.solve(until=float(time))
            measured.append((np.mean(step.state.stress.values[:,0,0]),
                             np.mean(step.temperature.value.x.array)))
        measured = np.asarray(measured).T
        errors.append((float(np.max(abs(measured[0]-expected[0,1:]))/1.e8),
                       float(np.max(abs(measured[1]-expected[1,1:]))/
                             np.max(abs(expected[1]-400.)))))
        bulk = 2.e11/(3.*(1.-2.*.3))
        assert np.min(1.e5-9.*bulk*1.e-10*measured[1]) > 0.
        history = step._heat_coupling.history
        assert max(row["heat_balance_relative"] for row in history) <= 1.e-8
        assert max(row["free_thermal_residual_relative"] for row in history) <= 1.e-8
    record_property("stress_temperature_errors_64_128_256", json.dumps(errors))
    assert np.all(np.diff(errors, axis=0) < 0.)
    assert max(errors[-1]) < .01
