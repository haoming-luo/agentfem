"""Independent work/dissipation checks before admitting a thermal source."""
import numpy as np
import pytest

from agentfem import constitutive
from test_creep_fatigue_references import _uniaxial_step
from test_norton_constant_load import make_step


def test_constant_stress_creep_dissipation_is_exact():
    step = make_step(8)
    step.solve()
    assert step.energy_history[-1].creep_dissipation == pytest.approx(.02, rel=1.e-8)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_relaxation_dissipation_separates_integration_defect(sign, record_property):
    young, initial, coefficient = 200000., 200., 1.e-4
    material = constitutive.isotropic_power_law(
        young=young, poisson=.3, density=1., coefficient=coefficient,
        reference_stress=100., stress_exponent=3.)
    final_stress = (initial**-2 + 2.*young*coefficient/100.**3*2.)**-.5
    exact = (initial**2-final_stress**2)/(2.*young)
    errors = []
    for count in (32, 64, 128, 256):
        step = _uniaxial_step(material, displacement=sign*.001, duration=2., count=count)
        step.solve()
        history = step.energy_history
        stress = np.array([sign*initial] + [frame.generalized_reaction/(sign*.001) for frame in history])
        defect = np.sum(np.diff(stress)**2)/(2.*young)
        residual = initial**2/(2.*young)-history[-1].elastic_strain_energy-history[-1].creep_dissipation
        assert residual == pytest.approx(defect, abs=1.e-9)
        assert all(frame.creep_dissipation_increment >= 0. for frame in history)
        errors.append(abs(history[-1].creep_dissipation-exact)/exact)
    assert np.all(np.diff(errors) < 0.)
    assert errors[-1] < .01
    record_property('relative_dissipation_errors_32_64_128_256', errors)
    record_property('continuous_dissipation', exact)
