# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Public COMSOL/NAFEMS time-hardening data, independently integrated."""

import math

import numpy as np
import pytest

from agentfem.constitutive import PowerLawCreep


@pytest.mark.parametrize("biaxial", [False, True])
@pytest.mark.parametrize("subdivisions", [1, 100])
@pytest.mark.parametrize("time_scale", [1., 3600.])
def test_published_stepped_load_preserves_physical_clock(
    biaxial, subdivisions, time_scale, record_property,
):
    coefficient = 3.125e-14
    law = PowerLawCreep(coefficient / (2. * time_scale), 5., -.5,
                        reference_stress=1., reference_time=time_scale)
    actual = np.zeros((3, 3))
    for start, stop, stress in ((0., 100., 200.), (100., 200., 250.)):
        tensor = np.diag([stress, stress if biaxial else 0., 0.])
        times = np.linspace(start, stop, subdivisions + 1) * time_scale
        for left, right in zip(times[:-1], times[1:], strict=True):
            actual += law.tensor_increment(tensor, left, right)
    equivalent = coefficient * (200.**5 * 10. + 250.**5 * (math.sqrt(200.) - 10.))
    direction = np.diag([.5, .5, -1.] if biaxial else [1., -.5, -.5])
    np.testing.assert_allclose(actual, equivalent * direction, rtol=1.e-12, atol=1.e-14)
    assert np.trace(actual) == pytest.approx(0., abs=1.e-14)
    # Published uniaxial table rounds coefficient and offset to five/four digits.
    printed = .03052 * math.sqrt(200.) - .2052
    assert equivalent == pytest.approx(printed, abs=5.e-5)
    # Resetting time at the switch incorrectly restarts primary creep.
    reset = coefficient * (200.**5 + 250.**5) * 10.
    assert abs(reset - equivalent) / equivalent > .5
    record_property("equivalent_creep_strain_200h", equivalent)
    record_property("axial_creep_strain_200h", float(actual[0, 0]))
