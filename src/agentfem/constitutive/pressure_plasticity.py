# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small-strain 3D pressure-dependent plasticity. Tension is positive."""
from dataclasses import dataclass, replace

import numpy as np

from ._invariant_material import DEV, ID, VOL, W, InvariantMaterial, moduli
from .user_material import MaterialStateSchema, MaterialStateVariable


@dataclass(frozen=True, kw_only=True)
class IsochoricDruckerPrager:
    """UFL perfect-plastic return at fixed effective mean stress.

    Yield: a tr(sigma') + b q <= k, with q the von Mises stress. Flow
    potential q gives zero plastic volume change even when a > 0. This
    is not the associated material driver below. No hardening or apex.
    """

    pressure_slope: float
    intercept: float
    mises_factor: float = 1.

    def __post_init__(self):
        params = self.pressure_slope, self.intercept, self.mises_factor
        if (not np.isfinite(params).all() or min(params) < 0. or self.mises_factor == 0.
                or max(self.pressure_slope, self.intercept) == 0.):
            raise ValueError("Require a,k >= 0, not both zero, and b > 0.")

    def strength(self, effective_mean):
        """The smooth return is admissible only at positive strength."""
        return (self.intercept - 3.*self.pressure_slope*effective_mean)/self.mises_factor

    def return_deviator(self, trial, effective_mean):
        """Return the deviator; check strength before committing the step."""
        import ufl
        if trial.ufl_shape != (3, 3):
            raise ValueError("Supply a 3D deviatoric trial stress.")
        strength = self.strength(effective_mean)
        q2 = 1.5*ufl.inner(trial, trial)
        # Keep elastic and zero-deviator states free of singular derivatives.
        active = ufl.gt(q2, strength*strength)
        return ufl.conditional(active, strength/ufl.sqrt(q2), 1.)*trial


@dataclass(frozen=True, kw_only=True)
class AssociatedDruckerPrager(InvariantMaterial):
    """Smooth cone a tr(sigma)+b q = intercept+hardening*p, p=integral sqrt(2/3 dPE:dPE).

    Negative hardening exhausts the cone irreversibly at zero strength.
    An optional parallel elastic solid carries the same total strain.
    No finite-strength apex return or fracture-energy regularization.
    """
    young: float
    poisson: float
    pressure_slope: float
    intercept: float
    mises_factor: float = 1.
    hardening: float = 0.
    parallel_young: float = 0.
    parallel_poisson: float = 0.
    stress_unit: str = "Pa"
    name = "3D associated Drucker-Prager"
    state_schema = MaterialStateSchema("associated_dp_3d", (
        MaterialStateVariable("PE", shape=(6,), unit="1"),
        MaterialStateVariable("PBAR", unit="1")), version="1")

    def __post_init__(self):
        self._define(("young", "intercept", "hardening", "parallel_young"),
                     ("poisson", "pressure_slope", "mises_factor", "parallel_poisson"))
        bulk, shear = moduli(self.young, self.poisson)
        a, b = self.pressure_slope, self.mises_factor
        if self.intercept <= 0 or b <= 0 or a < 0:
            raise ValueError("Require intercept, mises_factor > 0 and pressure_slope >= 0.")
        if self.parallel_young < 0 or (not self.parallel_young and self.parallel_poisson):
            raise ValueError("Specify positive parallel_young to enable the elastic branch.")
        support = np.zeros((6, 6))
        if self.parallel_young:
            k, g = moduli(self.parallel_young, self.parallel_poisson)
            support = k*VOL + 2*g*DEV
        object.__setattr__(self, "_support", support)
        if 9*bulk*a*a + 3*shear*b*b + self.hardening*np.hypot(np.sqrt(2)*a, b) <= 0:
            raise ValueError("Softening makes the smooth return denominator non-positive.")

    def update(self, point):
        strain = self._strain(point)
        pe, p = point.state_old[:6], point.state_old[6]
        a, b, h = self.pressure_slope, self.mises_factor, self.hardening
        limit = -self.intercept/h if h < 0 else np.inf
        if not 0 <= p <= limit:
            raise ValueError("Plastic arc length outside the strength interval.")
        bulk, shear = moduli(self.young, self.poisson)
        mean = bulk*(ID @ (strain-pe))
        dev = 2*shear*(DEV @ (strain-pe))
        q = np.sqrt(1.5*((W*dev) @ dev))
        arc = np.hypot(np.sqrt(2)*a, b)
        denom = 9*bulk*a*a + 3*shear*b*b + h*arc
        dl = max(0., (3*a*mean+b*q-self.intercept-h*p)/denom)
        # The trial multiplier selects exhaustion before constructing a
        # finite-strength return. Never divide by q on a collapsed branch.
        if p + arc*dl >= limit:
            stress, tangent = np.zeros(6), np.zeros((6, 6))
            if p < limit:
                if q <= 32*np.finfo(float).eps*max(abs(mean), self.intercept):
                    raise ValueError("A purely hydrostatic apex return is not supported.")
                pe = pe + (limit-p)/arc*(a*ID + 1.5*b*dev/q)
            p = limit
        elif dl > 0:
            if q <= 3*shear*b*dl:
                raise ValueError("Finite-strength apex return is not supported.")
            ratio = 1 - 3*shear*b*dl/q
            stress = (mean-3*bulk*a*dl)*ID + ratio*dev
            pe = pe + dl*(a*ID + 1.5*b*dev/q)
            p += arc*dl
            dq = 3*shear*W*dev/q
            ddl = (3*bulk*a*ID + b*dq)/denom
            tangent = (bulk*np.outer(ID, ID-3*a*ddl) + 2*shear*ratio*DEV
                       - 3*shear*b*np.outer(dev/q, ddl-dl*dq/q))
        else:
            stress, tangent = mean*ID+dev, bulk*VOL+2*shear*DEV
        return self._response(stress + self._support @ strain, tangent + self._support,
                              np.r_[pe, p])


@dataclass(frozen=True, kw_only=True)
class ModifiedCamClay(InvariantMaterial):
    """Shifted Cam-Clay cap with constant shear and exponential volumetric elasticity.

    The positive cohesion offset permits a stress-free initial state. This is
    a single-phase small-strain law, not a pore-pressure or consolidation solver.
    """
    void_ratio: float
    preconsolidation_pressure: float
    cohesion: float
    critical_state_slope: float
    compression_index: float
    swelling_index: float
    shear_modulus: float
    stress_unit: str = "Pa"
    name = "Shifted modified Cam-Clay"
    # Cap evolution couples plastic volume and shear. The derivative of
    # this discrete return need not have major symmetry, even in Mandel form.
    tangent_convention = replace(InvariantMaterial.tangent_convention, symmetric=False)
    state_schema = MaterialStateSchema("modified_cam_clay", (
        MaterialStateVariable("PE_DEV", shape=(6,), unit="1"),
        MaterialStateVariable("TRAP", unit="1")), version="1")

    def __post_init__(self):
        self._define(("preconsolidation_pressure", "cohesion", "shear_modulus"),
                     ("void_ratio", "critical_state_slope", "compression_index", "swelling_index"))
        if self.void_ratio < 0 or not 0 < self.swelling_index < self.compression_index:
            raise ValueError("Require void_ratio >= 0 and 0 < swelling_index < compression_index.")
        if min(self.preconsolidation_pressure, self.cohesion,
               self.critical_state_slope, self.shear_modulus) <= 0:
            raise ValueError("Pressures, critical state slope and shear modulus must be positive.")

    def update(self, point):
        strain = self._strain(point)
        ep, trace = point.state_old[:6], point.state_old[6]
        if abs(ID @ ep) > 1.e-12:
            raise ValueError("PE_DEV must be deviatoric.")
        a = (1+self.void_ratio)/self.swelling_index
        b = (1+self.void_ratio)/(self.compression_index-self.swelling_index)
        # Normalize by the accepted shifted cap. Both consistency equations
        # and their stopping criteria are independent of the stress unit.
        c = self.cohesion
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            cap = (self.preconsolidation_pressure+c)*np.exp(-b*trace)
            trial = c*np.exp(-a*(ID @ strain-trace))/cap
        if not (0 < cap < np.inf and 0 < trial < np.inf):
            raise ValueError("Cam-Clay exponential outside representable pressure range.")
        g = self.shear_modulus/cap
        dev = 2*g*(DEV @ strain-ep)
        m2 = self.critical_state_slope**2
        h = 6*g/m2
        shear_term = 1.5*((W*dev) @ dev)/m2
        pressure, ratio, d = trial, 1., 0.
        grad_d, grad_gamma = np.zeros((2, 6))
        if trial*(trial-1) + shear_term > 1.e-14:
            # d = minus plastic volume increment. Start at the exact
            # hydrostatic return, then restore the deviatoric contribution.
            d = max(0., np.log(trial)/(a+b))
            gamma = d*np.exp(-b*d)
            for _ in range(40):
                pressure, limit = trial*np.exp(-a*d), np.exp(b*d)
                ratio, n = 1/(1+h*gamma), 2*pressure-limit
                residual = np.array([pressure*(pressure-limit) + shear_term*ratio**2,
                                     d - gamma*n])
                jac = np.array([[-pressure*(a*n+b*limit), -2*h*shear_term*ratio**3],
                                [1+gamma*(2*a*pressure+b*limit), -n]])
                if abs(residual[0]) <= 1.e-13*limit**2 and abs(residual[1]) <= 1.e-14:
                    break
                dd, dg = np.linalg.solve(jac, -residual)
                d, gamma = d+dd, gamma+dg
                if gamma < 0 or not np.isfinite([d, gamma]).all():
                    raise ValueError("Invalid Cam-Clay return; reduce the strain increment.")
            else:
                raise ValueError("Cam-Clay return did not converge; reduce the strain increment.")
            # Implicit differentiation of both residuals at the accepted root.
            partials = np.array([-a*pressure*n*ID + h*ratio**2*W*dev,
                                 2*gamma*a*pressure*ID])
            grad_d, grad_gamma = np.linalg.solve(jac, -partials)
        stress = cap*ratio*dev + (c-cap*pressure)*ID
        tangent = cap*(2*g*ratio*DEV + a*pressure*np.outer(ID, ID+grad_d)
                       - h*ratio**2*np.outer(dev, grad_gamma))
        return self._response(stress, tangent, np.r_[ep+(1-ratio)*dev/(2*g), trace-d])
