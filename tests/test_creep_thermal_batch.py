# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Thermal batch parity, tangent, dispatch and transactional regression gates."""

import numpy as np
import pytest
from agentfem import constitutive


def test_evolving_temperature_activation_and_rotated_history(record_property):
    import json
    from pathlib import Path
    import runpy

    probe = Path(__file__).resolve().parents[1]/"tools/probe_thermal_creep_batch.py"
    evidence = runpy.run_path(str(probe))["main"]()
    assert evidence["accepted_point_updates"] == 2448
    record_property("scalar_batch_history", json.dumps(evidence))


def material(*, coefficient=1.e-3, exponent=3., activation_energy=60000.):
    elastic = constitutive.thermoelastic(
        young=2.e11, poisson=.3, density=4000., thermal_expansion=0.,
        conductivity=10., specific_heat=1000., reference_temperature=400.)
    return constitutive.isotropic_arrhenius_power_law(
        elastic=elastic, coefficient=coefficient, reference_stress=1.e8,
        stress_exponent=exponent, reference_temperature=400.,
        activation_energy=activation_energy)


def batch(law, strains, temperatures, **kwargs):
    return law.update_many(strains, time_start=0., time_end=kwargs.pop("end", 1.),
        creep_strain=np.zeros_like(strains), equivalent_creep_strain=np.zeros(len(strains)),
        temperature_values=temperatures, **kwargs)


@pytest.mark.parametrize("exponent", [.7, 1., 3.])
def test_thermal_batch_directional_tangent(exponent):
    law = material(exponent=exponent)
    rng = np.random.default_rng(8193)
    strain = rng.normal(size=(5, 3, 3))*1.e-3
    strain = .5*(strain+strain.swapaxes(1, 2))
    direction = rng.normal(size=strain.shape)
    direction = .5*(direction+direction.swapaxes(1, 2))
    temperatures = np.linspace(330., 470., len(strain))
    result = batch(law, strain, temperatures)
    tangent = np.einsum("nijkl,nkl->nij", result.algorithmic_tangent, direction)
    errors = []
    for h in (2.e-6, 1.e-6, 5.e-7):
        derivative = (batch(law, strain+h*direction, temperatures).stress-
                      batch(law, strain-h*direction, temperatures).stress)/(2*h)
        errors.append(np.linalg.norm(derivative-tangent)/np.linalg.norm(tangent))
    assert errors[-1] < 1.e-6
    if exponent != 1.:
        assert errors[1] < errors[0] and errors[2] < errors[1]


def test_extreme_finite_coefficient_has_no_effective_time_overflow():
    law = material(coefficient=1.e-320, activation_energy=1.e6)
    dependency = law.temperature_dependence
    temperature = 1./(1./400.-np.log(1.e20)*dependency.gas_constant/1.e6)
    strain = np.diag([.001, 0., 0.])
    reference = law.update(strain, time_start=0., time_end=1.e300,
        temperature=temperature, maximum_iterations=100)
    result = batch(law, strain[None], [temperature], end=1.e300,
                   maximum_iterations=100)
    np.testing.assert_allclose(result.stress[0], reference.stress, rtol=1.e-9, atol=2.e-8)
    np.testing.assert_allclose(result.creep_strain[0], reference.state.creep_strain,
                               rtol=1.e-9, atol=1.e-12)
    assert np.all(np.isfinite(result.algorithmic_tangent))


def test_mixed_underflow_and_active_rates():
    law = material(activation_energy=1.e6)
    strains = np.tile(np.diag([.001, 0., 0.]), (3, 1, 1))
    temperatures = np.array([1., 400., 410.])
    result = batch(law, strains, temperatures)
    assert result.equivalent_increment[0] == 0.
    for index, temperature in enumerate(temperatures):
        reference = law.update(strains[index], time_start=0., time_end=1., temperature=temperature)
        np.testing.assert_allclose(result.stress[index], reference.stress, rtol=1.e-9, atol=2.e-8)


@pytest.mark.parametrize("temperatures", [[0.], [-1.], [np.nan], [np.inf], [400., 401.]])
def test_bad_temperatures_are_rejected(temperatures):
    with pytest.raises(ValueError, match="temperatures"):
        batch(material(), np.zeros((1, 3, 3)), temperatures)


def test_empty_batch():
    result = batch(material(), np.zeros((0, 3, 3)), [])
    assert result.stress.shape == (0, 3, 3)
    assert result.algorithmic_tangent.shape == (0, 3, 3, 3, 3)


def test_nonfinite_effective_coefficient_is_rejected_without_clipping():
    law = material(coefficient=1.e300, activation_energy=1.e6)
    with pytest.raises(ValueError, match="finite"):
        batch(law, np.zeros((1, 3, 3)), [800.])


def test_overflowing_temperature_factor_is_not_hidden_by_zero_reference_rate():
    law = material(coefficient=0., activation_energy=1.e9)
    with pytest.raises(ValueError, match="finite"):
        batch(law, np.zeros((1, 3, 3)), [800.])


def test_compiled_scalar_keeps_live_values_and_replaces_field(monkeypatch):
    from agentfem import fields, mesh
    from agentfem.constitutive.quadrature import CreepQuadratureState, _QuadratureExpressionEvaluator
    from mpi4py import MPI
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (2, 1, 1),
                        cell_type="hexahedron", comm=MPI.COMM_WORLD)
    state = CreepQuadratureState.create(domain)
    temperature = fields.temperature(domain, value=400.)
    original = _QuadratureExpressionEvaluator.create
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(_QuadratureExpressionEvaluator, "create", counted)
    np.testing.assert_allclose(state.evaluate_scalar(temperature), 400.)
    temperature.value.interpolate(lambda x: 410.+2.*x[0])
    temperature.value.x.scatter_forward()
    actual = state.evaluate_scalar(temperature.value)
    assert MPI.COMM_WORLD.allreduce(np.min(actual, initial=np.inf), op=MPI.MIN) > 410.
    assert MPI.COMM_WORLD.allreduce(np.max(actual, initial=-np.inf), op=MPI.MAX) < 412.
    assert len(calls) == 1
    replacement = fields.temperature(domain, value=430.)
    np.testing.assert_allclose(state.evaluate_scalar(replacement), 430.)
    assert len(calls) == 2
    np.testing.assert_allclose(state.evaluate_scalar(temperature), actual)
    assert len(calls) == 3


def test_quadrature_batch_failure_preserves_accepted_state():
    from agentfem import mesh
    from agentfem.constitutive.quadrature import CreepQuadratureState
    from mpi4py import MPI
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (4, 2, 2),
                        cell_type="hexahedron", comm=MPI.COMM_WORLD)
    state = CreepQuadratureState.create(domain)
    strains = np.tile(np.diag([.001, 0., 0.]), (len(state.creep_strain.values), 1, 1))
    temperatures = np.full(len(strains), 400.)
    law = material()
    summary = state.update(strains, law, time_start=0., time_end=.1,
                           temperature_values=temperatures)
    assert summary["minimum_temperature"] == 400.
    assert summary["maximum_temperature"] == 400.
    state.commit()
    snapshot = state.snapshot()
    # A problem local to one rank must stop all ranks without committing.
    broken = temperatures.copy()
    if domain.comm.rank == 0:
        assert len(broken)
        broken[0] = np.nan
    with pytest.raises(ValueError, match="positive kelvin"):
        state.update(strains, law, time_start=.1, time_end=.2, temperature_values=broken)
    for key, expected in snapshot.items():
        np.testing.assert_array_equal(state.snapshot()[key], expected)
    state.rollback()
    state.update(strains, law, time_start=.1, time_end=.2, temperature_values=temperatures)
    state.commit()
    assert np.all(state.equivalent_creep_strain.values >= snapshot["equivalent_creep_strain"])


@pytest.mark.parametrize("kind", ["custom", "elastic_table"])
def test_unadmitted_materials_keep_scalar_dispatch(kind, monkeypatch):
    from agentfem import mesh
    from agentfem.constitutive.quadrature import CreepQuadratureState
    from agentfem.constitutive.creep import IsotropicCreepMaterial
    from mpi4py import MPI
    if kind == "custom":
        class Custom(IsotropicCreepMaterial):
            pass
        base = material()
        law = Custom(elastic=base.elastic, creep=base.creep,
                     temperature_dependence=base.temperature_dependence)
    else:
        from agentfem.materials.properties import TemperaturePropertyTable
        elastic = constitutive.temperature_dependent_thermoelastic(
            young=TemperaturePropertyTable([300., 500.], [2.e11, 1.5e11], name="young"),
            poisson=.3, density=4000., thermal_expansion=1.e-5, conductivity=10.,
            specific_heat=1000., reference_temperature=400.)
        law = constitutive.isotropic_power_law(elastic=elastic, coefficient=1.e-3,
            reference_stress=1.e8, stress_exponent=3.)
    def forbidden(*args, **kwargs):
        pytest.fail("Unadmitted material entered thermal batch dispatch")
    monkeypatch.setattr(type(law), "update_many", forbidden)
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                        cell_type="hexahedron", comm=MPI.COMM_SELF)
    state = CreepQuadratureState.create(domain)
    strains = np.tile(np.diag([.001, 0., 0.]), (len(state.creep_strain.values), 1, 1))
    temperatures = np.linspace(360., 440., len(strains))
    state.update(strains, law, time_start=0., time_end=.1, temperature_values=temperatures)
    expected = [law.update(s, time_start=0., time_end=.1, temperature=t).stress
                for s, t in zip(strains, temperatures, strict=True)]
    np.testing.assert_allclose(state.stress.values, expected, rtol=1.e-12)
