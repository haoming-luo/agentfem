# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Delayed accumulation retains absolute time and existing material history."""
from dataclasses import replace

import numpy as np
import pytest

from agentfem import constitutive
from agentfem.constitutive.creep import ImplicitCreepState
from test_coupled_creep_plasticity import _material


def material(family="power", activation=2.):
    elastic = dict(young=200000., poisson=.3, density=1.)
    if family == "sinh":
        return constitutive.isotropic_sinh(
            **elastic, coefficient=1.e-5, stress_scale=100., exponent=2.,
            activation_time=activation)
    if family == "thermal":
        return constitutive.isotropic_arrhenius_power_law(
            **elastic, coefficient=1.e-5, stress_exponent=3., reference_stress=100.,
            time_exponent=-.5, activation_energy=40000., reference_temperature=400.,
            activation_time=activation)
    return constitutive.isotropic_power_law(
        **elastic, coefficient=1.e-5, stress_exponent=3., reference_stress=100.,
        time_exponent=-.5, activation_time=activation)


@pytest.mark.parametrize("family", ["power", "sinh", "thermal"])
@pytest.mark.parametrize("activation", [-1., np.nan, np.inf, -np.inf])
def test_invalid_activation(family, activation):
    with pytest.raises(ValueError, match="activation_time"):
        material(family, activation)


def test_default_identity_and_explicit_activation():
    normal = material(activation=0.)
    assert "activation_time" not in normal.as_dict()
    assert replace(normal, activation_time=0.).as_dict() == normal.as_dict()
    assert material().as_dict()["activation_time"] == 2.


@pytest.mark.parametrize("scale", [1.e-3, 3600.])
def test_activation_uses_model_time_units(scale):
    original = material()
    converted = replace(
        original, activation_time=original.activation_time*scale,
        creep=replace(original.creep, coefficient=original.creep.coefficient/scale,
                      reference_time=original.creep.reference_time*scale))
    strain = np.diag([.002, -.001, -.001])
    reference = original.update(strain, time_start=1., time_end=3.)
    actual = converted.update(strain, time_start=scale, time_end=3.*scale)
    np.testing.assert_allclose(actual.stress, reference.stress, rtol=1.e-11, atol=1.e-12)
    np.testing.assert_allclose(actual.state.creep_strain, reference.state.creep_strain,
                               rtol=1.e-11, atol=1.e-12)


@pytest.mark.parametrize("family", ["power", "sinh", "thermal"])
@pytest.mark.parametrize("end", [.5, 2.])
def test_inactive_creep_retains_old_state_and_elastic_tangent(family, end):
    law = material(family)
    old = ImplicitCreepState(np.diag([.0002, -.0001, -.0001]), .0002)
    strain = np.diag([.002, -.001, -.001])
    kwargs = {"temperature": 450.} if family == "thermal" else {}
    update = law.update(strain, time_start=0., time_end=end, state=old, **kwargs)
    expected = np.einsum("ijkl,kl->ij", law.elastic_tangent(), strain-old.creep_strain)
    np.testing.assert_allclose(update.stress, expected, rtol=1.e-13, atol=1.e-12)
    np.testing.assert_array_equal(update.algorithmic_tangent, law.elastic_tangent())
    np.testing.assert_array_equal(update.state.creep_strain, old.creep_strain)
    assert update.state.equivalent_creep_strain == old.equivalent_creep_strain
    assert update.equivalent_increment == 0.


@pytest.mark.parametrize("family", ["power", "sinh", "thermal"])
def test_crossing_interval_preserves_absolute_time_and_tangent(family):
    law = material(family)
    ordinary = replace(law, activation_time=0.)
    strain = np.diag([.002, -.001, -.001])
    kwargs = {"temperature": 450.} if family == "thermal" else {}
    update = law.update(strain, time_start=1., time_end=3., **kwargs)
    expected = ordinary.update(strain, time_start=2., time_end=3., **kwargs)
    np.testing.assert_allclose(update.stress, expected.stress, rtol=1.e-11, atol=1.e-12)
    np.testing.assert_allclose(update.state.creep_strain, expected.state.creep_strain,
                               rtol=1.e-11, atol=1.e-12)
    direction = np.diag([.7, -.2, .1])
    eps = 1.e-8
    numerical = (law.update(strain+eps*direction, time_start=1., time_end=3., **kwargs).stress
                 - law.update(strain-eps*direction, time_start=1., time_end=3., **kwargs).stress)/(2*eps)
    exact = np.einsum("ijkl,kl->ij", update.algorithmic_tangent, direction)
    np.testing.assert_allclose(exact, numerical, rtol=1.e-5, atol=1.e-7)
    if family != "sinh":
        wrong_clock = ordinary.update(strain, time_start=0., time_end=1., **kwargs)
        assert not np.allclose(update.stress, wrong_clock.stress)


@pytest.mark.parametrize("family", ["power", "sinh"])
@pytest.mark.parametrize("interval", [(0., 1.), (1., 2.), (1., 3.), (3., 4.)])
def test_batch_matches_scalar(family, interval):
    law = material(family)
    strain = np.array([np.zeros((3, 3)), np.diag([.002, -.001, -.001]), np.eye(3)*.001])
    batch = law.update_many(strain, time_start=interval[0], time_end=interval[1],
                            creep_strain=np.zeros_like(strain), equivalent_creep_strain=np.zeros(3))
    for i, selected in enumerate(strain):
        scalar = law.update(selected, time_start=interval[0], time_end=interval[1])
        np.testing.assert_allclose(batch.stress[i], scalar.stress, rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(batch.creep_strain[i], scalar.state.creep_strain,
                                   rtol=1.e-11, atol=1.e-12)
        np.testing.assert_allclose(batch.algorithmic_tangent[i], scalar.algorithmic_tangent,
                                   rtol=1.e-11, atol=1.e-10)


@pytest.mark.parametrize("chaboche", [False, True])
def test_plasticity_remains_active_before_creep(chaboche):
    joint = _material(chaboche=chaboche)
    joint = replace(joint, creep=replace(joint.creep, activation_time=2.))
    strain = np.diag([.004, -.002, -.002])
    update = joint.update(strain, time_start=0., time_end=2.)
    expected = joint.plastic.update(strain)
    np.testing.assert_allclose(update.stress, expected.stress, rtol=1.e-11, atol=1.e-9)
    np.testing.assert_allclose(update.algorithmic_tangent, expected.algorithmic_tangent,
                               rtol=1.e-11, atol=1.e-7)
    assert update.creep_increment == 0.
    assert update.plastic_increment > 0.
    later = joint.update(strain, time_start=1., time_end=3., state=update.state)
    ordinary = replace(joint, creep=replace(joint.creep, activation_time=0.))
    reference = ordinary.update(strain, time_start=2., time_end=3., state=update.state)
    np.testing.assert_allclose(later.stress, reference.stress, rtol=1.e-11, atol=1.e-12)
    np.testing.assert_allclose(later.state.creep.creep_strain, reference.state.creep.creep_strain,
                               rtol=1.e-11, atol=1.e-12)


def test_inactive_sinh_does_not_evaluate_overflowing_flow():
    law = material("sinh")
    strain = np.diag([10., -5., -5.])
    update = law.update(strain, time_start=0., time_end=1.)
    assert np.isfinite(update.stress).all()
    assert update.equivalent_increment == 0.


def test_inactive_creep_does_not_disable_thermal_expansion():
    elastic = constitutive.thermoelastic(
        young=200000., poisson=.3, density=1., thermal_expansion=1.e-5,
        conductivity=1., specific_heat=1., reference_temperature=400.)
    law = constitutive.isotropic_arrhenius_power_law(
        elastic=elastic, coefficient=1.e-5, stress_exponent=3., reference_stress=100.,
        activation_energy=40000., reference_temperature=400., activation_time=2.)
    update = law.update(np.zeros((3, 3)), time_start=0., time_end=1., temperature=450.)
    expected = -3.*law.bulk_modulus*1.e-5*50.*np.eye(3)
    np.testing.assert_allclose(update.stress, expected, rtol=1.e-12, atol=1.e-12)
    assert update.equivalent_increment == 0.


@pytest.mark.parametrize("times", [(-1., 2.), (2., 2.), (3., 2.), (0., np.inf), (np.nan, 2.)])
def test_active_duration_rejects_invalid_interval(times):
    with pytest.raises(ValueError, match="time_start"):
        material().active_duration(*times)


@pytest.mark.parametrize("activation", [.8, 1.])
@pytest.mark.parametrize("portable", [False, True])
def test_structural_activation_exact_strain_and_restart(tmp_path, activation, portable):
    from test_norton_constant_load import make_step

    def prepared():
        return make_step(8, activation_time=activation)

    full = prepared()
    full.solve()
    expected = np.diag([1., -.5, -.5])*1.e-4*(2.-activation)
    np.testing.assert_allclose(full.state.creep_strain.values,
                               np.broadcast_to(expected, full.state.creep_strain.values.shape),
                               rtol=1.e-8, atol=1.e-12)
    assert full.accepted_time == 2.
    # Every increment before activation has exactly zero accumulated creep.
    assert all(frame.creep_dissipation == 0. for frame in full.energy_history
               if frame.time <= activation)
    partial = prepared()
    partial.solve(until=.5)
    assert partial.accepted_time == .5
    np.testing.assert_array_equal(partial.state.creep_strain.values, 0.)
    checkpoint = partial.save_checkpoint(tmp_path / "before-activation.npz", portable=portable)
    resumed = prepared()
    resumed.load_checkpoint(checkpoint)
    resumed.solve()
    np.testing.assert_allclose(resumed.solution.x.array, full.solution.x.array,
                               rtol=1.e-10, atol=1.e-12)
    for key, value in full.state.snapshot().items():
        np.testing.assert_allclose(resumed.state.snapshot()[key], value, rtol=1.e-10, atol=1.e-12)
    incompatible = make_step(8, activation_time=activation+.1)
    with pytest.raises((ValueError, RuntimeError), match="identity|material|signature|match"):
        incompatible.load_checkpoint(checkpoint)
    assert incompatible.accepted_time == 0.
    np.testing.assert_array_equal(incompatible.state.creep_strain.values, 0.)


def test_accuracy_indicator_uses_active_interval_without_clock_reset():
    from test_norton_constant_load import make_step
    step = make_step(8, activation_time=1.)
    step.material = replace(step.material, creep=replace(step.material.creep, time_exponent=-.5))
    stress = np.broadcast_to(np.diag([100., 0., 0.]), step.state.stress.values.shape)
    assert step._creep_strain_error_estimate(stress, stress, time_start=0., time_end=1.) == 0.
    actual = step._creep_strain_error_estimate(stress, stress, time_start=.5, time_end=2.)
    expected = 1.e-4*(1.-2.**-.5)
    assert actual == pytest.approx(expected, rel=1.e-12)


def test_adaptive_accuracy_does_not_reject_inactive_creep():
    from agentfem import steps
    from test_norton_constant_load import make_step
    step = make_step(8, activation_time=1.)
    step.incrementation = steps.automatic(initial=.25, minimum=.01, maximum=.5)
    step.creep_strain_error_tolerance = 1.e-9
    step.solve()
    assert step.accepted_time == 2.
    expected = np.diag([.0001, -.00005, -.00005])
    np.testing.assert_allclose(step.state.creep_strain.values,
                               np.broadcast_to(expected, step.state.creep_strain.values.shape),
                               rtol=1.e-8, atol=1.e-12)
