# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Nonzero-expansion admission against independent frozen references."""

import numpy as np
import pytest

from test_creep_heat_feedback import make_step
from test_creep_heat_reversible_reference import (
    CAPACITY, EXPANSION, YOUNG, relaxation_reference,
)


def coupled(count=8, **kwargs):
    return make_step(count, alpha=EXPANSION, heat_capacity=CAPACITY,
                     coupling_options={"heat_capacity_basis": "constant_stress"}, **kwargs)


def test_capacity_basis_and_positive_capacity_are_explicit():
    from agentfem.step_providers import StepCapabilityError
    with pytest.raises(StepCapabilityError, match="heat_capacity_basis"):
        make_step(alpha=EXPANSION, heat_capacity=CAPACITY)
    with pytest.raises(ValueError, match="constant-strain capacity"):
        make_step(alpha=EXPANSION, coupling_options={"heat_capacity_basis": "constant_stress"})


def test_constant_stress_expansion_and_heat_match_exact_reference(record_property):
    step = coupled()
    result = step.solve_result()
    np.testing.assert_allclose(step.temperature.value.x.array, 400.045, rtol=0., atol=1.e-8)
    strain = step.state.evaluate_strain(step._strain_evaluator)
    np.testing.assert_allclose(strain[:,0,0], .00250045, rtol=0., atol=1.e-10)
    rows = step._heat_coupling.history
    assert max(row["heat_balance_relative"] for row in rows) < 1.e-8
    reversible = sum(row["reversible_heat_increment"] for row in rows)
    assert abs(reversible) < 1.e-8
    record_property("reversible_heat_joule", reversible)
    assert result.metadata["creep_heat_coupling"]["heat_capacity_basis"] == "constant_stress"
    assert result.histories["reversible_heat_increment"].unit == "J"


@pytest.mark.parametrize("sign", [-1., 1.])
def test_relaxation_first_screen(sign):
    step = coupled(32, restrained=True, sign=sign)
    step.solve()
    reference = relaxation_reference([0.,2.], sign=sign)
    np.testing.assert_allclose(np.mean(step.state.stress.values[:,0,0]),
                               reference[0,-1], rtol=.04)
    # Screening only: final admission uses the frozen 64/128/256 <1% ladder.
    assert np.sign(np.mean(step.temperature.value.x.array)-400.) == np.sign(reference[1,-1]-400.)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_relaxation_refinement_meets_frozen_one_percent_gate(sign, record_property):
    import json
    errors = []
    for count in (64, 128, 256):
        step = coupled(count, restrained=True, sign=sign)
        times = np.linspace(0., 2., count+1)
        expected = relaxation_reference(times, sign=sign)
        measured = []
        for time in times[1:]:
            step.solve(until=float(time))
            measured.append((np.mean(step.state.stress.values[:,0,0]),
                             np.mean(step.temperature.value.x.array)))
        measured = np.asarray(measured).T
        errors.append((float(np.max(abs(measured[0]-expected[0,1:]))/1.e8),
                       float(np.max(abs(measured[1]-expected[1,1:]))/
                             np.max(abs(expected[1]-400.)))))
        assert max(row["heat_balance_relative"] for row in step._heat_coupling.history) < 1.e-8
    record_property("stress_temperature_errors_64_128_256", json.dumps(errors))
    assert np.all(np.diff(errors, axis=0) < 0.)
    assert max(errors[-1]) < .01


def test_elastic_signed_stress_cycle_meets_exact_entropy_reference(record_property):
    import json
    errors = []
    for per_leg in (32, 64, 128):
        step = coupled(4*per_leg, fraction=0., creep_coefficient=0.)
        step.solution.x.array[:] = 0.
        # Four legs over the unchanged 2 s physical interval.
        step.amplitude = lambda time: float(np.interp(time, [0., .5, 1., 1.5, 2.], [0.,1.,0.,-1.,0.]))
        times = np.linspace(0., 2., 4*per_leg+1)
        exact_stress = np.interp(times, [0., .5, 1., 1.5, 2.], [0.,1.e8,0.,-1.e8,0.])
        exact_temperature = 400.*np.exp(-EXPANSION*exact_stress/CAPACITY)
        measured = []
        for i, time in enumerate(times[1:], 1):
            step.solve(until=float(time))
            stress = step.state.stress.values
            np.testing.assert_allclose(stress[:,0,0], exact_stress[i], rtol=0., atol=1.)
            np.testing.assert_allclose(stress[:,(1,2),(1,2)], 0., rtol=0., atol=1.)
            measured.append(float(np.mean(step.temperature.value.x.array)))
        errors.append(float(np.max(abs(np.asarray(measured)-exact_temperature[1:]))/
                            np.max(abs(exact_temperature-400.))))
        assert sum(row["generated_heat_increment"] for row in step._heat_coupling.history) == 0.
        assert any(row["reversible_heat_increment"] < 0. for row in step._heat_coupling.history)
        assert any(row["reversible_heat_increment"] > 0. for row in step._heat_coupling.history)
    record_property("temperature_errors_32_64_128_per_leg", json.dumps(errors))
    assert np.all(np.diff(errors) < 0.)
    assert errors[-1] < .01


def test_reversible_restart_preserves_both_heat_channels(tmp_path):
    full = coupled(16, restrained=True)
    full.solve()
    interrupted = coupled(16, restrained=True)
    interrupted.solve(until=1.)
    path = tmp_path / "joint.npz"
    interrupted.save_checkpoint(path)
    recovered = coupled(16, restrained=True)
    recovered.load_checkpoint(path)
    recovered.solve()
    np.testing.assert_allclose(recovered.solution.x.array, full.solution.x.array, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(recovered.temperature.value.x.array, full.temperature.value.x.array,
                               rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(recovered._heat_coupling.source.values,
                               full._heat_coupling.source.values, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(recovered._heat_coupling.reversible_source.values,
                               full._heat_coupling.reversible_source.values, rtol=1.e-10, atol=1.e-12)
    assert len(recovered._heat_coupling.history) == len(full._heat_coupling.history)
