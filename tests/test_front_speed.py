# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from agentfem import fracture, results, verification


def _series(x, t=None, **units):
    return results.HistoryResult("connected", np.arange(len(x)) if t is None else t, x, **units)


def _claim(record, expected):
    speed = record["speed"]
    claim = verification.VerificationClaim.compare(
        name="speed", observable="connected", actual=[] if speed is None else speed,
        expected=expected, absolute_tolerance=1.e-12, reference="Hand-fitted fixture",
        evidence=record,
    )
    assert json.loads(json.dumps(claim.as_dict(), allow_nan=False))["evidence"] == record
    return claim.status


def test_front_observation_clock_distinguishes_advances_and_holds():
    front = _series([0, 0, 1, 1, 2, 3, 3, 4], unit="mm", abscissa_unit="ms")
    window = dict(connected=front, start_position=0., end_position=4.)
    events = fracture.fit_front_speed(**window, sampling="events")
    uniform = fracture.fit_front_speed(**window, sampling="uniform")
    assert events["indices"] == [2, 4, 5, 7]
    assert (events["start_time"], events["end_time"]) == (2., 7.)
    assert events["speed_unit"] == "mm/ms"
    assert uniform["samples"] == 8
    assert _claim(events, 8/13) == "passed"
    assert _claim(uniform, 25/42) == "passed"
    assert _claim(uniform, 8/13) == "failed"


def test_short_front_and_a_detached_hit_cannot_establish_speed():
    # The distant hit is an independent channel; it never completes the window.
    result = results.SimulationResult(name="front")
    result.add_histories(np.arange(5), {"connected": [0., .1, .2, .4, .5],
                                        "farthest": [0., .1, .2, .4, 5.]})
    front = result.histories["connected"]
    report = fracture.fit_front_speed(connected=front, start_position=-.5, end_position=.5)
    assert report["samples"] == 4 and report["reason"] == "incomplete_position_window"
    assert report["observed_end_position"] == .5
    assert report["speed"] is None and report["speed_unit"] is None
    assert _claim(report, 0.) == "inconclusive"
    for mode, reason in (("events", "insufficient_samples"),
                         ("uniform", "insufficient_distinct_positions")):
        jump = fracture.fit_front_speed(connected=_series([0., 0., 2., 2.]),
                                        start_position=0., end_position=2., sampling=mode)
        assert jump["reason"] == reason and jump["speed"] is None


def test_front_window_uses_observed_rows_and_physical_tolerances():
    front = _series([0., 1.-1e-13, 1., 2., 3.], [0., 1., 2., 4., 7.])
    fit = fracture.fit_front_speed(connected=front, start_position=1., end_position=3.,
                                   position_tolerance=1e-12, advance_tolerance=1e-9)
    assert fit["indices"] == [1, 3, 4] and fit["speed"] == pytest.approx(1/3)
    with pytest.raises(ValueError, match="equally spaced"):
        fracture.fit_front_speed(connected=front, start_position=1., end_position=3., sampling="uniform")
    scaled = _series(np.array([0., 1., 2., 4.])*1e-12, abscissa_unit=None)
    tiny = fracture.fit_front_speed(connected=scaled, start_position=0., end_position=4.e-12)
    assert tiny["r_squared"] == pytest.approx(27/28)
    assert tiny["speed"] == pytest.approx(1.5e-12, abs=1.e-24)


@pytest.mark.parametrize("values, changes", [
    ([0., 1., .5], {}), ([[0.], [1.], [2.]], {}), ([0., 1., 2.], {"minimum_samples": 2}),
    ([0., 1., 2.], {"sampling": "interpolate"}), ([0., 1., 2.], {"position_tolerance": -1.}),
])
def test_invalid_front_observations_are_not_insufficient_windows(values, changes):
    with pytest.raises(ValueError):
        fracture.fit_front_speed(connected=_series(values), start_position=0., end_position=2., **changes)


def test_empty_and_unlabeled_front_never_infer_a_speed_unit():
    window = dict(start_position=0., end_position=3.)
    empty = fracture.fit_front_speed(connected=_series([]), **window)
    assert empty["samples"] == 0 and _claim(empty, 0.) == "inconclusive"
    raw = fracture.fit_front_speed(connected=_series([0., 1., 2., 3.]), **window)
    assert raw["speed"] == pytest.approx(1.) and raw["speed_unit"] is None
    with pytest.raises(ValueError, match="time axis"):
        fracture.fit_front_speed(connected=_series([0., 1., 2., 3.], abscissa_name="load"), **window)
