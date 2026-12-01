# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Known backward-Euler roots, independent of a global FEM trajectory."""
import numpy as np
import pytest

from agentfem import constitutive
from agentfem.constitutive.plasticity import von_mises


@pytest.mark.parametrize("duration", [.001, .1, 1., 10., 1000.])
@pytest.mark.parametrize("time_exponent", [0., -.5, .5])
def test_power_law_inverse_rate_bracket(duration, time_exponent):
    material = constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=3.125e-14,
        stress_exponent=5., time_exponent=time_exponent,
    )
    expected = 100.
    rate = 3.125e-14 * expected**5 * duration**time_exponent
    trial = expected + 3 * material.shear_modulus * duration * rate
    strain = np.diag([1., -.5, -.5]) * trial / (3 * material.shear_modulus)
    scalar = material.update(strain, time_start=0., time_end=duration)
    batch = material.update_many(
        strain[None], time_start=0., time_end=duration,
        creep_strain=np.zeros((1, 3, 3)), equivalent_creep_strain=[0.],
    )
    assert von_mises(scalar.stress) == pytest.approx(expected, rel=1e-9)
    assert scalar.equivalent_increment == pytest.approx(duration * rate, rel=1e-9)
    np.testing.assert_allclose(batch.stress[0], scalar.stress, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(batch.algorithmic_tangent[0], scalar.algorithmic_tangent,
                               rtol=1e-12, atol=1e-8)


def test_inverse_bracket_does_not_erase_tiny_positive_creep():
    material = constitutive.isotropic_power_law(
        young=200000., poisson=.3, density=1., coefficient=1.e-20,
        reference_stress=100., stress_exponent=3.)
    strain = np.diag([1., -.5, -.5])*100./(3.*material.shear_modulus)
    scalar = material.update(strain, time_start=0., time_end=1.)
    assert scalar.equivalent_increment == pytest.approx(1.e-20, rel=1.e-13, abs=0.)
    batch = material.update_many(strain[None], time_start=0., time_end=1.,
        creep_strain=np.zeros((1, 3, 3)), equivalent_creep_strain=[0.])
    assert batch.equivalent_creep_strain[0] == pytest.approx(1.e-20, rel=1.e-13, abs=0.)


@pytest.mark.parametrize("stress_unit", [1., 1.e6])
@pytest.mark.parametrize("dt", [1./32, 1./64, 1./128, 1./256])
def test_local_residual_scales_with_strain_not_unit_floor(stress_unit, dt):
    # Construct a known backward-Euler root, independently of FEM/heat code.
    material = constitutive.isotropic_power_law(
        young=2.e11/stress_unit, poisson=.3, density=1., coefficient=1.e-3,
        reference_stress=1.e8/stress_unit, stress_exponent=3., time_exponent=1.)
    expected_stress = 1.e8/stress_unit
    expected_increment = dt*.002
    trial = expected_stress + 3.*material.shear_modulus*expected_increment
    strain = np.diag([1., -.5, -.5])*trial/(3.*material.shear_modulus)
    scalar = material.update(strain, time_start=2.-dt, time_end=2.)
    batch = material.update_many(strain[None], time_start=2.-dt, time_end=2.,
        creep_strain=np.zeros((1, 3, 3)), equivalent_creep_strain=[0.])
    assert scalar.equivalent_increment == pytest.approx(expected_increment, rel=1.e-10, abs=0.)
    assert batch.equivalent_increment[0] == pytest.approx(expected_increment, rel=1.e-10, abs=0.)
    assert von_mises(scalar.stress) == pytest.approx(expected_stress, rel=1.e-11)
