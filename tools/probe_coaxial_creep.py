# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Isolated isotropic-root experiment, not an installed solver or public API.

This probe assumes already validated material inputs and compares only its
algebra. Production admission must retain the original public validation.
"""

import json
import time
import numpy as np
from scipy.optimize import brentq
from agentfem import constitutive
from agentfem.constitutive.creep import ImplicitCreepState, _flow_rate_slope
from agentfem.constitutive._creep_plasticity import (
    CreepPlasticityState, CreepPlasticityUpdate, _BASIS, _DEV, _vector, _tensor,
)


def scalar_update(law, strain, *, time_start, time_end, state=None, temperature=None):
    old = law.initial_state() if state is None else state
    mechanical = np.asarray(strain)-law.creep.thermal_strain(temperature)
    trial_strain = mechanical-old.creep.creep_strain-old.plastic.plastic_strain
    G = law.plastic.shear_modulus
    dev = trial_strain-np.trace(trial_strain)/3.*np.eye(3)
    s0 = _vector(2.*G*dev)
    q0 = np.sqrt(1.5*np.dot(s0, s0))
    if q0 == 0.:
        return law.update(strain, time_start=time_start, time_end=time_end,
                          state=state, temperature=temperature)
    dt = max(0., time_end-max(time_start, law.creep.activation_time))
    rate_law = (law.creep.creep if law.creep.temperature_dependence is None else
                law.creep.temperature_dependence.at_temperature(temperature))
    p0 = old.plastic.equivalent_plastic_strain
    y0 = law.plastic.current_yield_stress(p0)

    def remaining_stress(c):
        trial = max(0., q0-3.*G*c)
        if trial <= y0:
            return trial
        p = law.plastic._plastic_multiplier(trial, p0, 3.*G)
        return law.plastic.current_yield_stress(p0+p)

    def residual(c):
        rate = 0. if dt == 0. else _flow_rate_slope(rate_law, remaining_stress(c), time_end)[0]
        return c-dt*rate

    c = (0. if residual(0.) == 0. else
         brentq(residual, 0., q0/(3.*G), xtol=5.e-324, rtol=1.e-14))
    direction = 1.5*s0/q0
    delta = _tensor(c*direction)
    plastic = law.plastic.update(mechanical-old.creep.creep_strain-delta, old.plastic)
    stress = _vector(plastic.stress)
    s = _DEV@stress
    q = np.sqrt(1.5*np.dot(s, s))
    rate, slope = (0., 0.) if dt == 0. else _flow_rate_slope(rate_law, q, time_end)
    direction_final = 1.5*s/q if q else np.zeros(6)
    derivative = (1.5*rate/q*_DEV+(slope-rate/q)*np.outer(direction_final, direction_final)
                  if q else 1.5*slope*_DEV)
    cp = np.einsum("aij,ijkl,bkl->ab", _BASIS, plastic.algorithmic_tangent, _BASIS)
    tangent = np.linalg.solve(np.eye(6)+dt*cp@derivative, cp)
    # Check the original tensor equation, not just the new scalar equation.
    checked = law.plastic.update(mechanical-old.creep.creep_strain
                                 -dt*_tensor(rate*direction_final), old.plastic,
                                 linearization="none")
    norm = float(np.linalg.norm(stress-_vector(checked.stress)))
    if norm > 1.e-10*max(1., law.plastic.yield_stress):
        raise RuntimeError(f"Original tensor residual failed: {norm}")
    return CreepPlasticityUpdate(
        stress=_tensor(stress),
        state=CreepPlasticityState(ImplicitCreepState(old.creep.creep_strain+delta,
            old.creep.equivalent_creep_strain+c), plastic.state),
        algorithmic_tangent=np.einsum("aij,ab,bkl->ijkl", _BASIS, tangent, _BASIS),
        creep_increment=c, plastic_increment=plastic.plastic_multiplier_increment,
        creep_work=float(np.dot(stress, _vector(delta))), plastic_energy=plastic.energy_increment,
        local_iterations=0, residual_norm=norm)


def main():
    if hasattr(constitutive.CreepPlasticityMaterial, "_update_coaxial"):
        raise RuntimeError("Historical prototype: run against the pre-optimization installed candidate (35ca9ef4); use test_coaxial_creep.py for current-source comparisons.")
    rng = np.random.default_rng(20261130)
    maxima = dict(stress=0., tangent=0., creep=0., plastic=0., energy=0.)
    derivative_error = 0.
    points = 0
    boundary_points = 0
    started = time.perf_counter()
    for hardening in (0., 1500., "table"):
        plastic = (constitutive.J2TabulatedIsotropicHardening(200000., .3,
            constitutive.TabulatedIsotropicHardening((0., .002, .01), (200., 240., 280.)))
            if hardening == "table" else constitutive.J2LinearIsotropicHardening(200000., .3, 200., hardening))
        for kind in ("zero", "power", "primary", "sinh", "arrhenius", "activation"):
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
            law = constitutive.CreepPlasticityMaterial(creep=creep, plastic=plastic)
            old = law.initial_state()
            candidate_old = law.initial_state()
            for index in range(30):
                strain = rng.normal(size=(3, 3))*.003
                strain = (strain+strain.T)/2.
                kwargs = dict(time_start=float(index), time_end=float(index+1),
                              temperature=400.+10.*np.sin(index) if kind == "arrhenius" else None)
                expected = law.update(strain, state=old, **kwargs)
                actual = scalar_update(law, strain, state=candidate_old, **kwargs)
                values = {
                    "stress": (actual.stress, expected.stress),
                    "tangent": (actual.algorithmic_tangent, expected.algorithmic_tangent),
                    "creep": (actual.state.creep.creep_strain, expected.state.creep.creep_strain),
                    "plastic": (actual.state.plastic.plastic_strain, expected.state.plastic.plastic_strain),
                    "energy": (list(vars(actual.plastic_energy).values()), list(vars(expected.plastic_energy).values())),
                }
                for name, (a,b) in values.items():
                    a,b = np.asarray(a),np.asarray(b)
                    maxima[name] = max(maxima[name], float(np.linalg.norm(a-b)/max(1.e-12,np.linalg.norm(b))))
                    tolerance = {"stress": (1.e-9, 2.e-8), "tangent": (1.e-8, 1.e-6),
                                 "creep": (1.e-10, 1.e-12), "plastic": (1.e-10, 1.e-12),
                                 "energy": (1.e-9, 1.e-10)}[name]
                    np.testing.assert_allclose(a,b, rtol=tolerance[0], atol=tolerance[1],
                                               err_msg=f"{hardening}/{kind}/{index}/{name}")
                if index % 10 == 0:
                    direction = np.array([[.2,.1,-.05],[.1,-.3,.04],[-.05,.04,.1]])
                    h = 1.e-8
                    finite_difference = (
                        scalar_update(law, strain+h*direction, state=candidate_old, **kwargs).stress
                        - scalar_update(law, strain-h*direction, state=candidate_old, **kwargs).stress)/(2*h)
                    exact = np.einsum("ijkl,kl->ij", actual.algorithmic_tangent, direction)
                    error = float(np.linalg.norm(finite_difference-exact)/np.linalg.norm(exact))
                    derivative_error = max(derivative_error, error)
                    assert error < 1.e-6
                old = expected.state
                candidate_old = actual.state
                points += 1
    # Independent boundary screen: vanishing deviator, yield/table switches,
    # and a wide physical-time range, without changing either solver's gates.
    for hardening in (0., 1500., "table"):
        plastic = (constitutive.J2TabulatedIsotropicHardening(200000., .3,
            constitutive.TabulatedIsotropicHardening((0., .002, .01), (200., 240., 280.)))
            if hardening == "table" else constitutive.J2LinearIsotropicHardening(200000., .3, 200., hardening))
        for exponent in (1., 3.):
            law = constitutive.CreepPlasticityMaterial(
                creep=constitutive.isotropic_power_law(young=200000., poisson=.3,
                    density=1., coefficient=1.e-5, reference_stress=100., stress_exponent=exponent),
                plastic=plastic)
            for dt in (1.e-8, 1., 1.e4):
                for amplitude in (0., 1.e-14, 1.e-7, 200./(3*plastic.shear_modulus), .004):
                    strain = .001*np.eye(3)+amplitude*np.diag([1., -.5, -.5])
                    kwargs = dict(time_start=0., time_end=dt)
                    expected = law.update(strain, **kwargs)
                    actual = scalar_update(law, strain, **kwargs)
                    np.testing.assert_allclose(actual.stress, expected.stress, rtol=1.e-9, atol=2.e-8)
                    np.testing.assert_allclose(actual.algorithmic_tangent, expected.algorithmic_tangent,
                                               rtol=1.e-8, atol=1.e-6)
                    np.testing.assert_allclose(actual.state.creep.creep_strain,
                                               expected.state.creep.creep_strain, rtol=1.e-10, atol=1.e-12)
                    boundary_points += 1
    print(json.dumps(dict(points=points, maximum_relative_errors=maxima,
                          boundary_points=boundary_points,
                          maximum_directional_derivative_error=derivative_error,
                          probe_seconds=time.perf_counter()-started)))


if __name__ == "__main__":
    main()
