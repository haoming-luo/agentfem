# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Accepted two-way temperature enters the ordinary same-point damage path."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from agentfem import assessments, results
from test_creep_heat_feedback import make_step


def reference():
    factor = 40000./8.31446261815324
    response = solve_ivp(lambda t, y: [2250.*1.e-3*np.exp(factor*(1./400.-1./y[0]))],
                         (0., 2.), [400.], method="DOP853", rtol=1.e-12,
                         atol=1.e-12, dense_output=True)
    assert response.success
    integral = quad(lambda t: np.exp(factor*(1./400.-1./response.sol(t)[0]))/1000.,
                    .25, 2., epsabs=1.e-14, epsrel=1.e-12)[0]
    identity = (response.sol(2.)[0]-response.sol(.25)[0])/2250.
    assert integral == pytest.approx(identity, rel=1.e-10)
    return integral


def build(count):
    return make_step(count, activation_energy=40000.,
                     material_points=(results.material_point("center", cell=0, point=0),))


def assess(result):
    stress = result.histories["center.S"]
    temperature = result.histories["center.TEMP"]
    creep = result.histories["center.CE"]
    np.testing.assert_array_equal(stress.abscissa, temperature.abscissa)
    np.testing.assert_array_equal(stress.abscissa, creep.abscissa)
    assert stress.abscissa_unit == "s" and temperature.unit == "K"
    return assessments.creep_damage_from_result(result,
        stress_history="center.S", temperature_history="center.TEMP", stress_component=(0, 0),
        dwells=(assessments.DwellInterval(.25, 2.),),
        rupture_time=lambda s, t: (float("inf") if s == 0. else
            1000.*(1.e8/abs(s))**3*np.exp(-40000./8.31446261815324*(1./400.-1./t))),
        rupture_source="synthetic feedback verification; Pa, s, K",
        stress_unit=stress.unit, time_unit="s", stress_measure="signed Cauchy 11",
        quadrature_subdivisions=4, maximum_source_interval=2./64.)


def test_heat_feedback_damage_refines_to_independent_integral(record_property):
    expected = reference()
    errors = []
    for count in (64, 128, 256):
        result = build(count).solve_result()
        errors.append(abs(assess(result).damage/expected-1.))
    record_property("reference_damage", expected)
    record_property("damage_relative_errors_64_128_256", errors)
    assert np.all(np.diff(errors) < 0.)
    assert errors[-1] < .01


def test_heat_feedback_damage_restart_and_archive(tmp_path):
    from test_transient_heat_to_creep import reload_histories
    full = build(64).solve_result()
    partial = build(64)
    partial.solve(until=1.)
    checkpoint = partial.save_checkpoint(tmp_path / "feedback.npz")
    resumed = build(64)
    resumed.load_checkpoint(checkpoint)
    actual = resumed.solve_result()
    expected = assess(full)
    assert assess(actual).damage == pytest.approx(expected.damage, rel=1.e-10, abs=1.e-12)
    assert actual.metadata["material_point_history"] == full.metadata["material_point_history"]
    for name in ("center.S", "center.TEMP", "center.CE"):
        np.testing.assert_allclose(actual.histories[name].values, full.histories[name].values,
                                   rtol=1.e-10, atol=1.e-12)
    archived = reload_histories(actual, tmp_path / "histories.json")
    assert assess(archived).damage == pytest.approx(expected.damage, rel=1.e-10, abs=1.e-12)
