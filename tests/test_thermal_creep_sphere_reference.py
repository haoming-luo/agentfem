# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the temperature convention before the NAFEMS sphere structural run."""
import math

import numpy as np
import pytest
from agentfem import constitutive


@pytest.mark.parametrize("radius", [200., 350., 500.])
@pytest.mark.parametrize("stress", [1., 11.5, 21.1])
def test_absolute_arrhenius_rate_matches_reference_normalized_api(radius, stress):
    temperature = 333.*(1.+100./radius)
    law = constitutive.ArrheniusPowerLawCreep(
        coefficient=3.e-6*math.exp(-12500./400.), stress_exponent=5.5,
        activation_energy=12500.*8.31446261815324, reference_temperature=400.)
    expected = 3.e-6*stress**5.5*math.exp(-12500./temperature)
    actual = law.at_temperature(temperature).equivalent_rate(stress, time=1.)
    assert actual == pytest.approx(expected, rel=1.e-12, abs=0.)


def test_sphere_probe_recovery_preserves_a_linear_radial_field():
    from tools.thermal_creep_sphere_check import spherical_stress_probes

    radius = np.repeat([200., 350., 500.], 2)
    theta = np.tile([.2, .8], 3)
    coordinates = np.column_stack((radius*np.cos(theta), radius*np.sin(theta)))
    probes = spherical_stress_probes(coordinates, 2.+radius*.04)
    for key, value in probes.items():
        assert value == pytest.approx(2.+float(key)*.04)


def test_sphere_probe_does_not_extrapolate_missing_surface_samples():
    from tools.thermal_creep_sphere_check import spherical_stress_probes

    probes = spherical_stress_probes(np.asarray([[210., 0.], [490., 0.]]), np.asarray([1., 2.]))
    assert probes["205.0"] is None
    assert probes["495.0"] is None
    assert probes["350.0"] == pytest.approx(1.5)
