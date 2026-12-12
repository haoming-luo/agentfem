"""Independent elastic and elastic-perfectly-plastic section references."""

from copy import deepcopy

import numpy as np
import pytest

from agentfem.constitutive.plasticity import J2LinearIsotropicHardening
from agentfem.materials._history_section import integrate_section


def material(yield_stress=250., hardening=0.):
    return J2LinearIsotropicHardening(young=210000., poisson=.3,
        yield_stress=yield_stress, hardening_modulus=hardening)


@pytest.mark.parametrize("offset", [0., .03])
def test_elastic_section_abd_and_shear_convention(offset):
    E, nu, t = 210000., .3, .2
    Q = E/(1-nu**2)*np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])
    expected = np.block([[t*Q, t*offset*Q],
                         [t*offset*Q, (t**3/12+t*offset**2)*Q]])
    strain = np.array([1, -2, 3, -4, 5, 6])*1e-6
    response = integrate_section(material(), strain, thickness=t, offset=offset)
    np.testing.assert_allclose(response.tangent, expected, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(response.resultant, expected@strain, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(response.stresses[:, 2, :], 0., atol=1e-10)


def test_plastic_condensed_tangent_fixed_history():
    law = material(hardening=1200.)
    first = integrate_section(law, [.003, -.0004, .001, .02, -.01, .008], thickness=.2)
    strain = np.array([.004, .001, -.0004, .03, .02, .005])
    response = integrate_section(law, strain, thickness=.2, committed_states=first.trial_states)
    numerical = np.empty((6, 6))
    for i in range(6):
        h = np.zeros(6); h[i] = 1e-7
        plus = integrate_section(law, strain+h, thickness=.2, committed_states=first.trial_states)
        minus = integrate_section(law, strain-h, thickness=.2, committed_states=first.trial_states)
        numerical[:, i] = (plus.resultant-minus.resultant)/2e-7
    assert np.linalg.norm(numerical-response.tangent)/np.linalg.norm(numerical) < 2e-6
    np.testing.assert_allclose(response.tangent, response.tangent.T, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(response.stresses[:, 2, :], 0., atol=1e-7)


def test_equibiaxial_plastic_bending_and_elastic_unloading(record_property):
    law = material()
    t, k = .2, .04
    C = law.young/(1-law.poisson)
    a = law.yield_stress/(C*k)
    exact = law.yield_stress*(t*t/4 - a*a/3)
    values = []
    for points in (5, 11, 31):
        response = integrate_section(law, [0, 0, 0, k, k, 0], thickness=t, points=points)
        values.append(response.resultant[3])
        np.testing.assert_allclose(response.resultant[:3], 0., atol=1e-10)
    record_property("moments_n5_n11_n31", values)
    record_property("exact_equibiaxial_moment", exact)
    assert abs(values[-1]/exact-1) < .005
    assert abs(values[-1]-exact) < abs(values[0]-exact)
    change = 1e-5
    unloaded = integrate_section(law, [0, 0, 0, k-change, k-change, 0], thickness=t,
                                 points=31, committed_states=response.trial_states)
    assert (response.resultant[3]-unloaded.resultant[3])/change == pytest.approx(C*t**3/12, rel=1e-8)
    # Zero external moment after elastic springback: the remaining curvature
    # is nonzero, while the *same* accepted plastic history is retained.
    remaining = k-response.resultant[3]/(C*t**3/12)
    springback = integrate_section(law, [0, 0, 0, remaining, remaining, 0], thickness=t,
                                   points=31, committed_states=response.trial_states)
    np.testing.assert_allclose(springback.resultant, 0., atol=1e-9)
    assert remaining > 0.
    for before, after in zip(response.trial_states, springback.trial_states):
        np.testing.assert_allclose(before.plastic_strain, after.plastic_strain, atol=1e-12)


def test_rejected_evaluation_does_not_modify_accepted_section():
    law = material(hardening=1000.)
    first = integrate_section(law, [.002, .001, .0003, .01, .02, 0], thickness=.2)
    old = deepcopy(first.trial_states)
    with pytest.raises(RuntimeError, match="no history accepted"):
        integrate_section(law, [.005, .003, 0, .02, .04, 0], thickness=.2,
                          committed_states=first.trial_states, maximum_iterations=1)
    for a, b in zip(old, first.trial_states):
        np.testing.assert_array_equal(a.plastic_strain, b.plastic_strain)
        assert a.equivalent_plastic_strain == b.equivalent_plastic_strain
    strain = [.003, .002, 0, .02, .03, 0]
    replay = integrate_section(law, strain, thickness=.2, committed_states=old)
    continued = integrate_section(law, strain, thickness=.2, committed_states=first.trial_states)
    np.testing.assert_array_equal(replay.resultant, continued.resultant)


@pytest.mark.parametrize("options", [{"points": 1}, {"points": True}, {"thickness": 0.},
                                      {"tolerance": 0.}, {"committed_states": ()}])
def test_invalid_section_is_rejected(options):
    args = {"thickness": .2, **options}
    with pytest.raises(ValueError):
        integrate_section(material(), np.zeros(6), **args)


def test_section_plane_stress_is_independent_of_stress_units():
    value = [.004, .001, .0002, .03, -.01, .005]
    base = integrate_section(material(hardening=1000.), value, thickness=.2)
    factor = 1e-12
    scaled = J2LinearIsotropicHardening(young=210000*factor, poisson=.3,
        yield_stress=250*factor, hardening_modulus=1000*factor)
    reduced = integrate_section(scaled, value, thickness=.2)
    np.testing.assert_allclose(reduced.transverse_strains, base.transverse_strains, atol=1e-11)
    np.testing.assert_allclose(reduced.resultant/factor, base.resultant, rtol=1e-8, atol=1e-7)
