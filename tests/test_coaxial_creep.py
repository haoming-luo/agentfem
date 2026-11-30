# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Coaxial optimization must preserve the general algorithm's contract."""

import inspect

import numpy as np
import pytest

from agentfem import constitutive
from agentfem.constitutive._creep_plasticity import CreepPlasticityMaterial


def material(hardening, kind):
    plastic = (constitutive.J2TabulatedIsotropicHardening(200000., .3,
        constitutive.TabulatedIsotropicHardening((0., .002, .01), (200., 240., 280.)))
        if hardening == "table" else constitutive.J2LinearIsotropicHardening(200000., .3, 200., hardening))
    common = dict(young=200000., poisson=.3, density=1., coefficient=1.e-5)
    if kind == "zero":
        common["coefficient"] = 0.
    if kind == "sinh":
        creep = constitutive.isotropic_sinh(**common, stress_scale=100., exponent=2.)
    elif kind == "arrhenius":
        creep = constitutive.isotropic_arrhenius_power_law(**common,
            reference_stress=100., stress_exponent=3., reference_temperature=400., activation_energy=40000.)
    else:
        creep = constitutive.isotropic_power_law(**common, reference_stress=100., stress_exponent=3.,
            time_exponent=1. if kind == "primary" else 0., activation_time=2.5 if kind == "activation" else 0.)
    return CreepPlasticityMaterial(creep=creep, plastic=plastic)


@pytest.mark.parametrize("hardening", [0., 1500., "table"])
@pytest.mark.parametrize("kind", ["zero", "power", "primary", "sinh", "arrhenius", "activation"])
def test_coaxial_matches_general_history(monkeypatch, hardening, kind):
    law = material(hardening, kind)
    rng = np.random.default_rng(20261130)
    fast_old, general_old = law.initial_state(), law.initial_state()
    for index in range(30):
        strain = rng.normal(size=(3, 3))*.003
        strain = (strain+strain.T)/2.
        kwargs = dict(time_start=float(index), time_end=float(index+1),
                      temperature=400.+10.*np.sin(index) if kind == "arrhenius" else None)
        actual = law.update(strain, state=fast_old, **kwargs)
        with monkeypatch.context() as selected:
            selected.setattr(CreepPlasticityMaterial, "_update_coaxial", CreepPlasticityMaterial._update_tensor)
            # A reference solve must be more accurate than the comparison
            # gate; the old default residual can accumulate across this path.
            expected = law.update(strain, state=general_old, tolerance=1.e-12, **kwargs)
        np.testing.assert_allclose(actual.stress, expected.stress, rtol=1.e-9, atol=2.e-8)
        np.testing.assert_allclose(actual.algorithmic_tangent, expected.algorithmic_tangent, rtol=1.e-8, atol=1.e-6)
        np.testing.assert_allclose(actual.state.creep.creep_strain, expected.state.creep.creep_strain,
                                   rtol=1.e-10, atol=1.e-12)
        np.testing.assert_allclose(actual.state.plastic.plastic_strain, expected.state.plastic.plastic_strain,
                                   rtol=1.e-10, atol=1.e-12)
        np.testing.assert_allclose(list(vars(actual.plastic_energy).values()),
                                   list(vars(expected.plastic_energy).values()), rtol=1.e-9, atol=1.e-10)
        fast_old, general_old = actual.state, expected.state


@pytest.mark.parametrize("dt", [1.e-8, 1., 1.e4])
@pytest.mark.parametrize("amplitude", [0., 1.e-14, 1.e-7, .004])
def test_coaxial_boundary_tangent(monkeypatch, dt, amplitude):
    law = material("table", "power")
    strain = .001*np.eye(3)+amplitude*np.diag([1., -.5, -.5])
    actual = law.update(strain, time_start=0., time_end=dt)
    with monkeypatch.context() as selected:
        selected.setattr(CreepPlasticityMaterial, "_update_coaxial", CreepPlasticityMaterial._update_tensor)
        expected = law.update(strain, time_start=0., time_end=dt)
    np.testing.assert_allclose(actual.stress, expected.stress, rtol=1.e-9, atol=2.e-8)
    np.testing.assert_allclose(actual.algorithmic_tangent, expected.algorithmic_tangent, rtol=1.e-8, atol=1.e-6)


def test_coaxial_iteration_failure_preserves_state():
    law = material("table", "power")
    old = law.initial_state()
    with pytest.raises(RuntimeError, match="converge"):
        law.update(np.diag([.004, -.002, -.002]), time_start=0., time_end=1.,
                   state=old, maximum_iterations=1)
    np.testing.assert_array_equal(old.creep.creep_strain, 0.)
    np.testing.assert_array_equal(old.plastic.plastic_strain, 0.)


@pytest.mark.parametrize("kwargs", [dict(time_start=-1., time_end=1.),
    dict(time_start=1., time_end=1.), dict(time_start=0., time_end=np.nan),
    dict(time_start=0., time_end=1., temperature=400.),
    dict(time_start=0., time_end=1., tolerance=np.nan)])
def test_coaxial_retains_public_validation(kwargs):
    with pytest.raises(ValueError):
        material(1500., "power").update(np.diag([.004, -.002, -.002]), **kwargs)


def test_j2_unit_addition_does_not_shift_positional_constructor():
    from agentfem.mechanics.plasticity import J2PlasticityStep
    parameters = inspect.signature(J2PlasticityStep).parameters
    assert parameters["unit_system"].kind == inspect.Parameter.KEYWORD_ONLY
    positional = [name for name, item in parameters.items() if item.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert positional[-5:] == ["study", "progress", "status_file", "step_number", "procedure"]


def test_material_subclass_keeps_general_dispatch(monkeypatch):
    class Extension(constitutive.J2LinearIsotropicHardening):
        pass
    base = material(1500., "power")
    law = CreepPlasticityMaterial(creep=base.creep, plastic=Extension(200000., .3, 200., 1500.))
    def forbidden(*args, **kwargs):
        raise AssertionError("An extension did not declare the built-in flow rule.")
    monkeypatch.setattr(CreepPlasticityMaterial, "_update_coaxial", forbidden)
    assert law.update(np.diag([.004, -.002, -.002]), time_start=0., time_end=1.).creep_increment > 0.


@pytest.mark.parametrize("hardening", [0., 1500., "table"])
def test_coaxial_rotation_covariance(hardening):
    law = material(hardening, "power")
    rotation, _ = np.linalg.qr(np.array([[.2,.7,.1],[-.4,.1,.8],[.6,-.3,.2]]))
    original, rotated = law.initial_state(), law.initial_state()
    for i, strain in enumerate((np.diag([.004,-.002,-.002]),
        np.array([[.002,.003,0.],[.003,-.001,0.],[0.,0.,-.001]]), np.diag([-.003,.001,.002]))):
        a = law.update(strain, state=original, time_start=float(i), time_end=float(i+1))
        b = law.update(rotation@strain@rotation.T, state=rotated,
                       time_start=float(i), time_end=float(i+1))
        np.testing.assert_allclose(b.stress, rotation@a.stress@rotation.T, rtol=1.e-10, atol=1.e-10)
        np.testing.assert_allclose(b.state.creep.creep_strain,
                                   rotation@a.state.creep.creep_strain@rotation.T, rtol=1.e-10, atol=1.e-12)
        np.testing.assert_allclose(b.algorithmic_tangent,
            np.einsum("ia,jb,kc,ld,abcd->ijkl", rotation, rotation, rotation, rotation,
                      a.algorithmic_tangent), rtol=1.e-9, atol=1.e-7)
        original, rotated = a.state, b.state
