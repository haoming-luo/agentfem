# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Published counting/usage and explicitly selected historical diagram checks."""

import json
from math import fsum

import numpy as np
import pytest

from agentfem import assessments, provenance, results
from agentfem.constitutive.fatigue import (
    BasquinCurve,
    FatigueAssessment,
    FatigueBlock,
    miner_damage,
    rainflow_cycles,
)

COMSOL = "https://doc.comsol.com/6.4/doc/com.comsol.help.models.fatigue.cycle_counting_benchmark/cycle_counting_benchmark.html"
DEWA = "Dewa et al., Metals 8(2),103 (2018), doi:10.3390/met8020103, section 4.2; historical research diagram"


def test_comsol_published_rainflow_and_binned_usage(record_property):
    # Modeling Instructions / Interpolation 1 ends at -2, unlike Table 1's +2.
    history = 10.0 * np.array([-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0])
    cycles = rainflow_cycles(history)
    # Table 3 resolves Table 2's inconsistent last amplitude (printed as 1).
    expected = [
        (20.0, -10.0, 0.5),
        (15.0, -5.0, 0.5),
        (40.0, 0.0, 0.5),
        (45.0, 5.0, 0.5),
        (40.0, 10.0, 0.5),
        (30.0, 10.0, 0.5),
        (20.0, 10.0, 1.0),
    ]
    assert sorted(
        (c.stress_amplitude, c.mean_stress, c.count) for c in cycles
    ) == sorted(expected)
    printed_lives = {
        (40.0, 0.0): 3.44e7,
        (45.0, 5.0): 2.31e6,
        (40.0, 10.0): 5.84e5,
        (30.0, 10.0): 1.45e6,
        (20.0, 10.0): 2.47e6,
    }
    contributions, references = [], []
    for cycle in cycles:
        amplitude, mean = cycle.stress_amplitude, cycle.mean_stress
        ai = min(int((amplitude - 15.0) / (30.0 / 7.0)), 6)
        mi = min(int((mean + 10.0) / 4.0), 4)
        a, m = 15.0 + (ai + 0.5) * 30.0 / 7.0, -10.0 + (mi + 0.5) * 4.0
        ratio = (m - a) / (m + a)
        assert -2.5 <= ratio <= -0.2
        coefficient, exponent = 94.0 * (ratio / -0.36) ** 1.15, -0.119
        exact_life = (a / coefficient) ** (1.0 / exponent)
        curve = BasquinCurve(
            coefficient / 2.0**exponent,
            exponent,
            endurance_limit=coefficient * (1.0e8) ** exponent,
        )
        contributions.append(
            miner_damage([FatigueBlock(a, cycle.count * 100000.0)], curve)
        )
        references.append(
            0.0 if exact_life >= 1.0e8 else cycle.count * 100000.0 / exact_life
        )
        if (amplitude, mean) in printed_lives:
            assert exact_life == pytest.approx(
                printed_lives[(amplitude, mean)], rel=0.02
            )
        else:
            assert exact_life >= 1.0e8
    damage = fsum(contributions)
    assert damage == pytest.approx(fsum(references), rel=1.0e-12)
    assert damage == pytest.approx(0.182, rel=0.01)
    record_property("source", COMSOL)
    record_property("binned_usage_100000_blocks", damage)


def diagram():
    return assessments.interaction_diagram(
        points=((0.0, 1.0), (0.1, 0.1), (1.0, 0.0)),
        name="Historical Alloy 617 diagram verification",
        source=DEWA,
    )


@pytest.mark.parametrize("dc", [0.0, 0.025, 0.1, 0.2, 0.55, 1.0])
def test_historical_bilinear_diagram_matches_independent_branches(dc):
    expected = 1.0 - 9.0 * dc if dc <= 0.1 else (1.0 - dc) / 9.0
    assert diagram().allowable_fatigue_damage(dc) == pytest.approx(
        expected, abs=1.0e-12
    )
    creep = assessments.creep_time_fraction(
        [
            assessments.CreepDamageBlock(
                duration=dc, rupture_time=1.0, source="synthetic unit-time fraction"
            )
        ]
    )
    for delta in (-1.0e-8, 0.0, 1.0e-8):
        df = max(0.0, expected + delta)
        fatigue = FatigueAssessment(
            (), df, float("inf") if df == 0.0 else 1.0 / df, source="synthetic ordinate"
        )
        combined = assessments.creep_fatigue(
            fatigue=fatigue, creep=creep, interaction=diagram()
        )
        assert combined.acceptable == (delta <= 0.0)
        assert combined.as_dict()["interaction"]["source"] == DEWA


@pytest.mark.parametrize("dc", [1.00001, 2.0])
def test_historical_diagram_rejects_exhausted_creep_axis(dc):
    creep = assessments.creep_time_fraction(
        [
            assessments.CreepDamageBlock(
                duration=dc, rupture_time=1.0, source="synthetic"
            )
        ]
    )
    assert not assessments.creep_fatigue(
        fatigue=FatigueAssessment((), 0.0, float("inf")),
        creep=creep,
        interaction=diagram(),
    ).acceptable


@pytest.mark.parametrize("stress_scale,unit", [(1.0, "MPa"), (1.0e6, "Pa")])
def test_resolved_relaxation_to_combined_damage_and_archive(
    tmp_path, record_property, stress_scale, unit
):
    result = results.SimulationResult("independent relaxation fixture")
    times = np.array([0.0, 1.0, 3.0])
    stress = stress_scale * (100.0 - 20.0 * times)
    result.add_history("stress", times, stress, unit=unit, abscissa_unit="s")
    result.add_history("temperature", times, [800.0] * 3, unit="K", abscissa_unit="s")
    path = result.write_manifest(
        tmp_path / "result.json", include_histories=True, history_storage="npz"
    )
    assert provenance.verify_manifest(path).verified
    restored = results.SimulationResult(result.name)
    for h in results.read_histories(path):
        restored.add_history(
            h.name, h.abscissa, h.values, unit=h.unit, abscissa_unit=h.abscissa_unit
        )
    # An independent closed full cycle: N=.5*(50/1000)^(-2)=200.
    from agentfem.constitutive.fatigue import assess_history

    fatigue = assess_history(
        [-50.0, 50.0, -50.0],
        BasquinCurve(1000.0, -0.5),
        source="synthetic zero-mean cycle, MPa",
    )
    assert fatigue.damage == pytest.approx(1.0 / 200.0, rel=1.0e-12)
    exact_dc = (100.0**4 - 40.0**4) / (80.0 * 1.0e9)
    exact_margin = 1.0 - 9.0 * exact_dc - 1.0 / 200.0
    errors, margins = [], []
    for subdivisions in (1, 2, 4, 8, 16):
        creep = assessments.creep_damage_from_result(
            restored,
            stress_history="stress",
            temperature_history="temperature",
            dwells=(assessments.DwellInterval(0.0, 3.0),),
            rupture_time=lambda s, t: 1.0e9 / (s / stress_scale) ** 3,
            rupture_source="synthetic tR=1e9/(sigma/MPa)^3 seconds at 800 K",
            stress_unit=unit,
            time_unit="s",
            stress_measure="signed axial",
            quadrature_subdivisions=subdivisions,
            maximum_source_interval=2.0,
        )
        errors.append(abs(creep.damage - exact_dc))
        combined = assessments.creep_fatigue(
            fatigue=fatigue, creep=creep, interaction=diagram()
        )
        margins.append(abs(combined.margin - exact_margin))
        assert creep.maximum_stress_sample_interval == 2.0
        assert combined.acceptable
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=1.0e-8)
    assert errors[-1] / exact_dc < 0.001
    np.testing.assert_allclose(margins, 9.0 * np.array(errors), atol=1.0e-12, rtol=0.0)
    combined.attach(restored)
    record = json.loads(json.dumps(combined.as_dict(), allow_nan=False))
    assert record["interaction"]["source"] == DEWA
    np.testing.assert_array_equal(restored.histories["stress"].values, stress)
    record_property("independent_creep_fraction", exact_dc)
    record_property("independent_combined_margin", exact_margin)
    record_property(
        "creep_fraction_relative_errors",
        json.dumps((np.array(errors) / exact_dc).tolist()),
    )


@pytest.mark.parametrize("life", [0.0, -1.0, float("nan"), -float("inf")])
def test_invalid_user_fatigue_life_is_rejected(life):
    class InvalidCurve:
        def cycles_to_failure(self, amplitude):
            return life

    with pytest.raises(ValueError, match="life"):
        miner_damage([FatigueBlock(1.0, 1.0)], InvalidCurve())


def test_explicit_endurance_and_unrepresentable_damage():
    class Curve:
        def cycles_to_failure(self, amplitude):
            return float("inf") if amplitude == 1.0 else 1.0e-300

    assert miner_damage([FatigueBlock(1.0, 1.0)], Curve()) == 0.0
    with pytest.raises(ValueError, match="damage"):
        miner_damage([FatigueBlock(2.0, 1.0e300)], Curve())
