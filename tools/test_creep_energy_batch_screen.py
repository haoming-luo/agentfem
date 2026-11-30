# SPDX-License-Identifier: Apache-2.0
"""Isolated, unpromoted energy prototype only; not a production regression.

Use with its prototype import path. The dispatch test intentionally fails on
unchanged core: the performance confirmation did not justify admission.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from agentfem import constitutive
from agentfem.mechanics.creep import ImplicitCreepStep
from agentfem.materials.properties import ElasticIsotropicProperties


@pytest.mark.parametrize("alpha", [None, 0., 1.e-5])
@pytest.mark.parametrize("plastic", [False, True])
@pytest.mark.parametrize("public_factory", [False, True])
def test_energy_uses_current_strain_stress_and_temperature(alpha, plastic, public_factory, monkeypatch):
    elastic = (ElasticIsotropicProperties(name="elastic", young=2.e11, poisson=.3, density=4000.)
               if alpha is None else constitutive.thermoelastic(
                   young=2.e11, poisson=.3, density=4000., thermal_expansion=alpha,
                   conductivity=10., specific_heat=1000., reference_temperature=400.))
    from agentfem.constitutive.creep import IsotropicCreepMaterial, PowerLawCreep
    material = IsotropicCreepMaterial(elastic=elastic,
        creep=PowerLawCreep(coefficient=1.e-3, reference_stress=1.e8, stress_exponent=3.))
    if public_factory:
        material = constitutive.isotropic_arrhenius_power_law(elastic=elastic,
            coefficient=1.e-3, reference_stress=1.e8, stress_exponent=3.,
            reference_temperature=400., activation_energy=60000.)
    rng = np.random.default_rng(67531)
    n = 17
    strain = rng.normal(size=(n, 3, 3))*1.e-3
    creep = rng.normal(size=(n, 3, 3))*1.e-4
    plastic_strain = rng.normal(size=(n, 3, 3))*1.e-4 if plastic else np.zeros_like(creep)
    temperature = np.linspace(300., 500., n)
    stress = rng.normal(size=(n, 3, 3))*1.e6
    weights = rng.uniform(.1, 2., n)
    state = SimpleNamespace(evaluate_strain=lambda evaluator: strain,
        creep_strain=SimpleNamespace(values=creep), stress=SimpleNamespace(points=[0]))
    if plastic:
        state.plastic_fields = {"plastic_strain": SimpleNamespace(values=plastic_strain)}
    def integrate(values, *, stress_contraction):
        assert stress_contraction
        return np.einsum("nij,nij,n->", values, stress, weights)
    step = SimpleNamespace(state=state, material=material, _strain_evaluator=None,
        _temperature_values=lambda: temperature, _integrate_energy=integrate)
    for _ in range(3):
        expected_strain = np.asarray([strain[i]-creep[i]-plastic_strain[i]
            -material.thermal_strain(float(temperature[i])) for i in range(n)])
        original = [a.copy() for a in (strain, creep, plastic_strain, temperature, stress)]
        expected = .5*integrate(expected_strain, stress_contraction=True)
        with monkeypatch.context() as patch:
            def forbidden(*args, **kwargs):
                pytest.fail("Built-in fixture did not enter the proposed energy batch path")
            patch.setattr(type(material), "thermal_strain", forbidden)
            assert ImplicitCreepStep._elastic_strain_energy(step) == pytest.approx(expected, rel=1.e-13, abs=1.e-12)
        for current, before in zip((strain, creep, plastic_strain, temperature, stress), original):
            np.testing.assert_array_equal(current, before)
        strain *= 1.2
        creep *= .7
        temperature += 7.
        stress *= -.8


@pytest.mark.parametrize("alpha", [0., 1.e-5])
def test_missing_temperature_matches_scalar_contract(alpha):
    from agentfem.constitutive.creep import IsotropicCreepMaterial, PowerLawCreep
    elastic = constitutive.thermoelastic(young=2.e11, poisson=.3, density=4000.,
        thermal_expansion=alpha, conductivity=10., specific_heat=1000., reference_temperature=400.)
    material = IsotropicCreepMaterial(elastic=elastic,
        creep=PowerLawCreep(coefficient=1.e-3, reference_stress=1.e8, stress_exponent=3.))
    state = SimpleNamespace(evaluate_strain=lambda _: np.ones((2, 3, 3)),
        creep_strain=SimpleNamespace(values=np.zeros((2, 3, 3))))
    step = SimpleNamespace(state=state, material=material, _strain_evaluator=None,
        _temperature_values=lambda: None,
        _integrate_energy=lambda values, **kwargs: float(np.sum(values)))
    if alpha:
        with pytest.raises(ValueError, match="absolute temperature"):
            ImplicitCreepStep._elastic_strain_energy(step)
    else:
        assert ImplicitCreepStep._elastic_strain_energy(step) == 9.


def test_custom_material_keeps_thermal_strain_override():
    from agentfem.constitutive.creep import IsotropicCreepMaterial, PowerLawCreep
    class Custom(IsotropicCreepMaterial):
        def thermal_strain(self, temperature):
            return np.diag([temperature, 2.*temperature, 3.*temperature])
    material = Custom(elastic=ElasticIsotropicProperties(name="elastic", young=2.e11,
        poisson=.3, density=4000.), creep=PowerLawCreep(
            coefficient=1.e-3, reference_stress=1.e8, stress_exponent=3.))
    state = SimpleNamespace(evaluate_strain=lambda _: np.ones((2, 3, 3)),
        creep_strain=SimpleNamespace(values=np.zeros((2, 3, 3))),
        stress=SimpleNamespace(points=[0]))
    step = SimpleNamespace(state=state, material=material, _strain_evaluator=None,
        _temperature_values=lambda: np.array([10., 20.]),
        _integrate_energy=lambda values, **kwargs: float(np.sum(values)))
    assert ImplicitCreepStep._elastic_strain_energy(step) == .5*(18.-180.)
