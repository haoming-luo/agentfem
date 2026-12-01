# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent thermodynamic design checks; no new runtime channel is implied."""

import numpy as np


def elastic(strain, young=2.e11, poisson=.3):
    shear = young/(2.*(1.+poisson))
    bulk = young/(3.*(1.-2.*poisson))
    return 2.*shear*strain+(bulk-2.*shear/3.)*np.trace(strain)*np.eye(3)


def compliance(stress, young=2.e11, poisson=.3):
    return (1.+poisson)/young*stress-poisson/young*np.trace(stress)*np.eye(3)


def potential(strain, temperature, capacity=1.e5, alpha=1.e-5, reference=400.):
    theta = temperature-reference
    e = strain-alpha*theta*np.eye(3)
    return .5*np.sum(e*elastic(e))+capacity*(theta-temperature*np.log1p(theta/reference))


def internal(stress, temperature, capacity=1.e5, alpha=1.e-5, reference=400.):
    return (.5*np.sum(stress*compliance(stress))+alpha*temperature*np.trace(stress)
            +capacity*(temperature-reference))


def test_potential_generates_stress_entropy_and_capacity():
    strain = np.array([[.001, .0002, -.0001], [.0002, -.0003, .00015], [-.0001, .00015, .0004]])
    direction = np.array([[.3, .2, -.1], [.2, -.2, .15], [-.1, .15, .4]])
    temperature, capacity, alpha = 420., 1.e5, 1.e-5
    stress = elastic(strain-alpha*(temperature-400.)*np.eye(3))
    h = 1.e-6
    numerical_work = (potential(strain+h*direction, temperature)-
                      potential(strain-h*direction, temperature))/(2*h)
    np.testing.assert_allclose(numerical_work, np.sum(stress*direction), rtol=1.e-10)
    entropy = alpha*np.trace(stress)+capacity*np.log(temperature/400.)
    entropy_errors = []
    for h in (.1, .05, .025):
        value = -(potential(strain, temperature+h)-potential(strain, temperature-h))/(2*h)
        entropy_errors.append(abs(value-entropy))
    assert entropy_errors[2] < entropy_errors[1] < entropy_errors[0]
    assert entropy_errors[-1]/abs(entropy) < 1.e-8
    h = .1
    numerical_capacity = -temperature*(potential(strain, temperature+h)-
        2.*potential(strain, temperature)+potential(strain, temperature-h))/h**2
    bulk = 2.e11/(3.*(1.-2.*.3))
    np.testing.assert_allclose(numerical_capacity, capacity-9.*bulk*alpha**2*temperature,
                               rtol=1.e-7)


def test_discrete_first_law_for_random_finite_endpoints():
    rng = np.random.default_rng(74129)
    capacity, alpha = 1.e5, 1.e-5
    signs = set()
    for beta in (0., .5, 1.):
        for _ in range(100):
            old = rng.normal(size=(3, 3))*2.e7
            old = .5*(old+old.T)
            delta = rng.normal(size=(3, 3))*1.e7
            delta = .5*(delta+delta.T)
            stress = old+delta
            dev = stress-np.trace(stress)*np.eye(3)/3.
            creep_increment = 1.e-5*dev/np.linalg.norm(dev)
            dissipation = np.sum(stress*creep_increment)
            before = rng.uniform(350., 450.)
            outflow = rng.uniform(-1000., 1000.)
            # Solve directly for the temperature increment. Subtracting two
            # absolute temperatures here discards the heat-balance precision.
            delta_temperature = (beta*dissipation-outflow-alpha*before*np.trace(delta))/(capacity+alpha*np.trace(delta))
            after = before+delta_temperature
            strain_increment = compliance(delta)+alpha*delta_temperature*np.eye(3)+creep_increment
            work = np.sum(stress*strain_increment)
            change = (.5*np.sum((stress+old)*compliance(delta))+
                      alpha*(after*np.trace(delta)+np.trace(old)*delta_temperature)+
                      capacity*delta_temperature)
            defect = .5*np.sum(delta*compliance(delta))+alpha*delta_temperature*np.trace(delta)
            residual = change+outflow+(1.-beta)*dissipation+defect-work
            scale = max(abs(change), abs(outflow), abs(dissipation), abs(work), 1.)
            assert abs(residual)/scale < 1.e-11
            signs.add(np.sign(after-before))
    assert signs == {-1., 1.}


def test_thermal_discretization_defect_can_be_negative():
    alpha, delta_temperature = 1.e-5, 1.
    # Fixed total strain, no creep: thermal expansion is fully restrained.
    delta_stress = elastic(-alpha*delta_temperature*np.eye(3))
    defect = (.5*np.sum(delta_stress*compliance(delta_stress))+
              alpha*delta_temperature*np.trace(delta_stress))
    bulk = 2.e11/(3.*(1.-2.*.3))
    np.testing.assert_allclose(defect, -4.5*bulk*alpha**2*delta_temperature**2, rtol=1.e-14)
    assert defect < 0.
