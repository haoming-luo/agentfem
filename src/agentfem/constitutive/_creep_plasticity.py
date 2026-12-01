# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Experimental simultaneous small-strain creep/plasticity local integration.

The bounded serial 3D consumer reuses the implicit creep Step. Plastic and creep
history are returned together; local trials always use the same accepted state.
"""

from dataclasses import dataclass, field

import numpy as np

from .creep import IsotropicCreepMaterial, ImplicitCreepState, PowerLawCreep, _flow_rate_slope
from .plasticity import (
    ChabocheCombinedHardening, ChabocheState, _J2IsotropicHardening,
    J2LinearIsotropicHardening, J2TabulatedIsotropicHardening,
    J2PlasticState, PlasticEnergyIncrement, _symmetric_tensor,
)
from ..materials.properties import TemperatureDependentThermoElasticProperties


# Orthonormal Mandel basis: Euclidean products equal tensor double contraction.
_BASIS = np.zeros((6, 3, 3))
for _a, (_i, _j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))):
    _BASIS[_a, _i, _j] = _BASIS[_a, _j, _i] = 1. if _i == _j else 1. / np.sqrt(2.)
_IDENTITY = np.array([1., 1., 1., 0., 0., 0.])
_DEV = np.eye(6) - np.outer(_IDENTITY, _IDENTITY) / 3.


def _vector(tensor):
    return np.einsum("aij,ij->a", _BASIS, tensor)


def _tensor(vector):
    return np.einsum("a,aij->ij", vector, _BASIS)


@dataclass(frozen=True)
class CreepPlasticityState:
    creep: ImplicitCreepState = field(default_factory=ImplicitCreepState)
    plastic: J2PlasticState | ChabocheState = field(default_factory=J2PlasticState)


@dataclass(frozen=True)
class CreepPlasticityUpdate:
    stress: np.ndarray
    state: CreepPlasticityState
    algorithmic_tangent: np.ndarray
    creep_increment: float
    plastic_increment: float
    creep_work: float
    plastic_energy: PlasticEnergyIncrement
    local_iterations: int
    residual_norm: float


@dataclass(frozen=True)
class CreepPlasticityMaterial:
    """Compose one creep branch with existing isotropic J2 or Chaboche.

    Solve sigma = P(eps - CE_old - dt flow(sigma), plastic_old), where P is
    the existing complete discrete plastic update. This is a simultaneous
    backward-Euler composition, not a one-pass operator split. If C_p is its
    tangent and L is the creep flow derivative, the consistent tangent is
    (I + dt C_p L)^(-1) C_p. No symmetry or coaxial flow is assumed.

    The first boundary uses constant elastic moduli and optional secant thermal
    strain / Arrhenius power-law rate through the creep material. Temperature-
    dependent plastic parameters, static recovery and finite strain are absent.
    """

    creep: IsotropicCreepMaterial
    plastic: J2LinearIsotropicHardening | J2TabulatedIsotropicHardening | ChabocheCombinedHardening
    name: str = "simultaneous creep and plasticity"
    stateful_constitutive = True

    @property
    def requires_temperature(self):
        return self.creep.requires_temperature

    @property
    def young(self):
        return self.creep.young

    @property
    def poisson(self):
        return self.creep.poisson

    @property
    def density(self):
        return self.creep.density

    def thermal_strain(self, temperature):
        return self.creep.thermal_strain(temperature)

    def stress_from_state(self, strain, state, *, temperature=None):
        elastic = (strain - state.creep.creep_strain - state.plastic.plastic_strain
                   - self.thermal_strain(temperature))
        return np.einsum("ijkl,kl->ij", self.plastic.elastic_tangent(), elastic)

    def __post_init__(self):
        if not isinstance(self.creep, IsotropicCreepMaterial):
            raise TypeError("creep must be an IsotropicCreepMaterial.")
        if not isinstance(self.plastic, (_J2IsotropicHardening, ChabocheCombinedHardening)):
            raise TypeError("plastic must be an isotropic J2 or Chaboche material.")
        if isinstance(self.creep.elastic, TemperatureDependentThermoElasticProperties):
            raise ValueError("Coupled integration currently requires constant elastic moduli.")
        if isinstance(self.creep.creep, PowerLawCreep) and self.creep.creep.stress_exponent < 1.:
            raise ValueError("Coupled flow requires stress exponent >= 1.")
        if not np.allclose([self.creep.young, self.creep.poisson],
                           [self.plastic.young, self.plastic.poisson], rtol=1.e-13, atol=0.):
            raise ValueError("Creep and plastic branches must share elastic moduli.")

    def initial_state(self):
        plastic = (self.plastic.initial_state() if isinstance(self.plastic, ChabocheCombinedHardening)
                   else J2PlasticState())
        return CreepPlasticityState(plastic=plastic)

    def update(self, total_strain, *, time_start, time_end, state=None,
               temperature=None, tolerance=1.e-10, maximum_iterations=60):
        if np.iscomplexobj(total_strain):
            raise ValueError("total_strain must be real.")
        strain = _symmetric_tensor(total_strain, label="total_strain")
        start, end = float(time_start), float(time_end)
        if not np.isfinite([start, end]).all() or not 0. <= start < end:
            raise ValueError("Require finite 0 <= time_start < time_end.")
        if not np.isfinite(tolerance) or tolerance <= 0. or maximum_iterations < 1:
            raise ValueError("Local tolerance and iteration limit must be positive.")
        old = self.initial_state() if state is None else state
        if not isinstance(old, CreepPlasticityState):
            raise TypeError("Coupled update requires CreepPlasticityState.")
        if isinstance(self.plastic, ChabocheCombinedHardening):
            if not isinstance(old.plastic, ChabocheState) or len(old.plastic.backstresses) != self.plastic.backstress_count:
                raise ValueError("Plastic state does not match Chaboche branch.")
        elif not isinstance(old.plastic, J2PlasticState):
            raise ValueError("Plastic state does not match J2 branch.")
        dt = (max(0.0, end - max(start, self.creep.activation_time))
              if self.creep.activation_time else end - start)
        # Also performs common temperature/rate validation. This predictor does
        # not commit either branch and uses the old plastic strain only.
        predictor = self.creep.update(
            strain - old.plastic.plastic_strain, time_start=start, time_end=end,
            state=old.creep, temperature=temperature,
        )
        law = (self.creep.creep if self.creep.temperature_dependence is None
               else self.creep.temperature_dependence.at_temperature(temperature))
        mechanical = strain - self.creep.thermal_strain(temperature)
        stress = _vector(predictor.stress)
        # Only these built-in isotropic yield surfaces have the proven coaxial
        # reduction. A subclass may change its flow rule; never infer support.
        method = (self._update_coaxial if type(self.plastic) in (
            J2LinearIsotropicHardening, J2TabulatedIsotropicHardening)
            else self._update_tensor)
        return method(mechanical, old, dt, end, law, stress, tolerance, maximum_iterations)

    def _update_coaxial(self, mechanical, old, dt, end, law, stress,
                        tolerance, maximum_iterations):
        """Equivalent scalar consistency solve with the original tensor check."""
        from scipy.optimize import brentq

        elastic_trial = mechanical - old.creep.creep_strain - old.plastic.plastic_strain
        shear3 = 3. * self.plastic.shear_modulus
        s0 = _vector((2. / 3.) * shear3 * (
            elastic_trial - np.trace(elastic_trial) / 3. * np.eye(3)))
        q0 = float(np.sqrt(1.5 * np.dot(s0, s0)))
        if q0 == 0.:
            return self._update_tensor(mechanical, old, dt, end, law, stress,
                                       tolerance, maximum_iterations)
        p0 = old.plastic.equivalent_plastic_strain
        y0 = self.plastic.current_yield_stress(p0)

        def residual(increment):
            trial = max(0., q0 - shear3 * increment)
            if trial > y0:
                plastic_increment = self.plastic._plastic_multiplier(trial, p0, shear3)
                trial = self.plastic.current_yield_stress(p0 + plastic_increment)
            rate = 0. if dt == 0. else _flow_rate_slope(law, trial, end)[0]
            return increment - dt * rate

        increment, iterations = 0., 1
        if residual(0.) != 0.:
            increment, info = brentq(residual, 0., q0 / shear3,
                xtol=np.nextafter(0., 1.), rtol=1.e-14,
                maxiter=int(maximum_iterations), full_output=True)
            iterations = int(info.iterations)
        delta = _tensor(increment * 1.5 * s0 / q0)
        plastic = self.plastic.update(mechanical - old.creep.creep_strain - delta, old.plastic)
        stress = _vector(plastic.stress)
        s = _DEV @ stress
        q = float(np.sqrt(1.5 * np.dot(s, s)))
        rate, slope = (0., 0.) if dt == 0. else _flow_rate_slope(law, q, end)
        direction = 1.5 * s / q if q > 0. else np.zeros(6)
        derivative = (1.5 * rate / q * _DEV + (slope - rate / q) * np.outer(direction, direction)
                      if q > 0. else 1.5 * slope * _DEV)
        flow = rate * direction
        if not np.isfinite(flow).all() or not np.isfinite(derivative).all():
            raise FloatingPointError("Nonfinite creep trial flow or derivative.")
        # The scalar root must also satisfy the old full tensor equation.
        checked = self.plastic.update(mechanical - old.creep.creep_strain - dt * _tensor(flow),
                                      old.plastic, linearization="none")
        norm = float(np.linalg.norm(stress - _vector(checked.stress)))
        if not np.isfinite(norm) or norm > tolerance * max(1., self.plastic.yield_stress):
            raise RuntimeError("Coupled creep/plasticity tensor residual did not converge; reduce the increment.")
        cp = np.einsum("aij,ijkl,bkl->ab", _BASIS, plastic.algorithmic_tangent, _BASIS)
        tangent = np.linalg.solve(np.eye(6) + dt * cp @ derivative, cp)
        return CreepPlasticityUpdate(
            stress=_tensor(stress),
            state=CreepPlasticityState(ImplicitCreepState(
                old.creep.creep_strain + delta, old.creep.equivalent_creep_strain + increment), plastic.state),
            algorithmic_tangent=np.einsum("aij,ab,bkl->ijkl", _BASIS, tangent, _BASIS),
            creep_increment=float(increment), plastic_increment=plastic.plastic_multiplier_increment,
            creep_work=float(np.dot(stress, _vector(delta))), plastic_energy=plastic.energy_increment,
            local_iterations=iterations, residual_norm=norm)

    def _update_tensor(self, mechanical, old, dt, end, law, stress,
                       tolerance, maximum_iterations):
        """General noncoaxial solve, also retained as the isotropic reference."""

        def response(candidate, *, linearize=True):
            s = _DEV @ candidate
            q = np.sqrt(1.5 * np.dot(s, s))
            # Inactive creep must not evaluate an irrelevant overflowing rate.
            rate, slope = (0.0, 0.0) if dt == 0.0 else _flow_rate_slope(law, q, end)
            if q > 0.:
                direction = 1.5 * s / q
                flow = rate * direction
            else:
                flow = np.zeros(6)
            if not np.isfinite(flow).all():
                raise FloatingPointError("Nonfinite creep trial flow.")
            creep_delta = dt * _tensor(flow)
            plastic = self.plastic.update(
                mechanical - old.creep.creep_strain - creep_delta, old.plastic,
                linearization="consistent" if linearize else "none")
            residual = candidate - _vector(plastic.stress)
            # Backtracking needs only the residual. It uses the identical
            # fixed-old-state plastic return, not a tangent approximation.
            if not linearize:
                return residual
            derivative = (1.5 * rate / q * _DEV + (slope - rate / q) * np.outer(direction, direction)
                          if q > 0. else 1.5 * slope * _DEV)
            if not np.isfinite(derivative).all():
                raise FloatingPointError("Nonfinite creep trial derivative.")
            cp = np.einsum("aij,ijkl,bkl->ab", _BASIS, plastic.algorithmic_tangent, _BASIS)
            jacobian = np.eye(6) + dt * cp @ derivative
            return residual, jacobian, cp, plastic, creep_delta, float(dt * rate)

        scale = max(1., self.plastic.yield_stress)
        for iteration in range(1, int(maximum_iterations) + 1):
            residual, jacobian, cp, plastic, delta, increment = response(stress)
            norm = float(np.linalg.norm(residual))
            if norm <= tolerance * scale:
                tangent = np.linalg.solve(jacobian, cp)
                return CreepPlasticityUpdate(
                    stress=_tensor(stress),
                    state=CreepPlasticityState(
                        ImplicitCreepState(old.creep.creep_strain + delta,
                                           old.creep.equivalent_creep_strain + increment), plastic.state),
                    algorithmic_tangent=np.einsum("aij,ab,bkl->ijkl", _BASIS, tangent, _BASIS),
                    creep_increment=increment,
                    plastic_increment=plastic.plastic_multiplier_increment,
                    creep_work=float(np.dot(stress, _vector(delta))),
                    plastic_energy=plastic.energy_increment,
                    local_iterations=iteration, residual_norm=norm,
                )
            correction = np.linalg.solve(jacobian, -residual)
            alpha = 1.
            for _ in range(24):
                trial = stress + alpha * correction
                try:
                    trial_residual = response(trial, linearize=False)
                except (FloatingPointError, OverflowError):
                    trial_residual = np.full(6, np.inf)
                if np.linalg.norm(trial_residual) < (1. - 1.e-4 * alpha) * norm:
                    stress = trial
                    break
                alpha *= 0.5
            else:
                raise RuntimeError("Coupled creep/plasticity local line search failed; reduce the increment.")
        raise RuntimeError("Coupled creep/plasticity did not converge; reduce the increment.")

    def as_dict(self):
        return dict(name=self.name, model="simultaneous_creep_plasticity",
                    creep=self.creep.as_dict(), plastic=self.plastic.as_dict(),
                    integration="simultaneous_backward_euler",
                    kinematics="small_strain", maturity="experimental_global_patch",
                    fem_quadrature_driver=True, global_scope="serial_3d_homogeneous")
