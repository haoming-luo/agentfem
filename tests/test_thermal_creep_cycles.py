# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Solved heat removal and thermal stress reversal, without fitted data."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from agentfem import assessments, results
from test_transient_heat_to_creep import heated_step


def reference():
    def rhs(t, stress):
        temperature = 400. + 25.*(1.-np.cos(np.pi*t))
        rate = 1.e-4*np.exp(40000./8.31446261815324*(1./400.-1./temperature))
        return -200000.*(1.e-5*25.*np.pi*np.sin(np.pi*t) + rate*(stress/100.)**3)

    trajectories = [solve_ivp(rhs, (0., 4.), [0.], method=method, dense_output=True,
                              rtol=1.e-11, atol=1.e-12) for method in ("DOP853", "Radau")]
    assert all(path.success for path in trajectories)
    times = np.linspace(0., 4., 257)
    np.testing.assert_allclose(trajectories[0].sol(times), trajectories[1].sol(times),
                               rtol=0., atol=1.e-7)
    return trajectories[0]


def damage(result):
    return assessments.creep_damage_from_result(
        result, stress_history="a.S", temperature_history="a.TEMP",
        stress_component=(0, 0), dwells=(assessments.DwellInterval(.25, 4.),),
        rupture_time=lambda s, t: float("inf") if s == 0. else 1.e9/abs(s)**3,
        rupture_source="synthetic verification: tR=1e9/abs(sigma_MPa)^3 seconds",
        stress_unit=result.histories["a.S"].unit, time_unit="s",
        stress_measure="signed Cauchy 11", quadrature_subdivisions=4,
        maximum_source_interval=.0625)


def test_heating_cooling_stress_and_life_refine(record_property):
    oracle = reference()
    expected_damage, quadrature_error = quad(lambda t: abs(oracle.sol(t)[0])**3/1.e9,
                                             .25, 4., epsabs=1.e-12, epsrel=1.e-10,
                                             points=[1., 2., 3.])
    assert quadrature_error < 1.e-10
    errors = []
    for count in (64, 128, 256, 512):
        step = heated_step(count, restrained=True, cyclic=True,
                           material_points=(results.material_point("a", cell=0),))
        result = step.solve_result()
        stress, temperature = result.histories["a.S"], result.histories["a.TEMP"]
        np.testing.assert_array_equal(stress.abscissa, temperature.abscissa)
        assert stress.abscissa_unit == "s" and temperature.unit == "K"
        times = np.asarray(stress.abscissa)
        discrete_temperature = 400. + (4./count)*np.cumsum(25.*np.pi*np.sin(np.pi*times))
        np.testing.assert_allclose(temperature.values, discrete_temperature, rtol=0., atol=1.e-8)
        actual = stress.values[:, 0, 0]
        assert np.min(actual) < 0. < np.max(actual)
        np.testing.assert_allclose(stress.values[:, 1:, 1:], 0., atol=1.e-6, rtol=0.)
        errors.append([
            float(np.max(abs(temperature.values-(400.+25.*(1.-np.cos(np.pi*times)))))/50.),
            float(np.max(abs(actual-oracle.sol(times)[0]))/100.),
            abs(damage(result).damage/expected_damage-1.),
        ])
    record_property("temperature_stress_damage_errors_64_128_256_512", errors)
    record_property("independent_damage", expected_damage)
    assert np.all(np.diff(np.asarray(errors), axis=0) < 0.)
    assert errors[-1][0] < .01 and errors[-1][1] < .01 and errors[-1][2] < .05


def test_cycle_checkpoint_retains_cooling_and_reversal(tmp_path):
    def make():
        return heated_step(64, restrained=True, cyclic=True,
                           material_points=(results.material_point("a", cell=0),))
    full = make().solve_result()
    partial = make()
    partial.solve(until=1.5)
    saved = partial.save_checkpoint(tmp_path / "cooling.npz")
    resumed = make()
    resumed.load_checkpoint(saved)
    recovered = resumed.solve_result()
    for name in ("S", "CE", "TEMP"):
        expected, actual = full.histories[f"a.{name}"], recovered.histories[f"a.{name}"]
        np.testing.assert_array_equal(actual.abscissa, expected.abscissa)
        np.testing.assert_allclose(actual.values, expected.values, rtol=1.e-10, atol=1.e-9)
    assert damage(recovered).damage == pytest.approx(damage(full).damage, rel=1.e-10, abs=1.e-12)
