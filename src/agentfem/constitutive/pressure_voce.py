# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Pressure-scaled shear modulus and exponential hardening in small strains."""
from dataclasses import dataclass, replace

import numpy as np

from ._invariant_material import DEV, ID, VOL, W, InvariantMaterial, moduli
from .small_strain_user_material import small_strain_tangent_convention
from .user_material import MaterialStateSchema, MaterialStateVariable


@dataclass(frozen=True, kw_only=True)
class PressureScaledVoceJ2(InvariantMaterial):
    """Radial return for a shared modulus and strength scaling.

    Unscaled yield stress is G0 times a Voce curve in equivalent plastic
    strain. At volumetric strain e, divide the entire stress by
    1 + (K0/G0) * pressure_slope * e * cbrt(1+e). Zero slope gives
    constant elastic moduli. No rate or temperature law is implied.
    """
    young: float
    poisson: float
    initial_ratio: float
    saturation_ratio: float
    hardening_ratio: float
    pressure_slope: float = 0.
    stress_unit: str = "Pa"
    name = "Pressure-scaled Voce J2"
    tangent_convention = replace(small_strain_tangent_convention(), symmetric=False)
    state_schema = MaterialStateSchema("pressure_scaled_voce", (
        MaterialStateVariable("PE", shape=(6,), unit="1"),
        MaterialStateVariable("P", unit="1")), version="1")

    def __post_init__(self):
        self._define(("young",), ("poisson", "initial_ratio", "saturation_ratio",
                                  "hardening_ratio", "pressure_slope"))
        moduli(self.young, self.poisson)
        if not 0 < self.initial_ratio < self.saturation_ratio or self.hardening_ratio <= 0:
            raise ValueError("Require 0 < initial_ratio < saturation_ratio and positive hardening_ratio.")

    def update(self, point):
        from scipy.optimize import brentq

        K, G = moduli(self.young, self.poisson)
        e = self._strain(point)
        pe, p = point.state_old[:6], point.state_old[6]
        tr = ID @ e
        d = 1 + (K/G) * self.pressure_slope * tr * np.cbrt(1+tr)
        if tr <= -1 or d <= 0 or p < 0:
            raise ValueError("Invalid volumetric strain, modulus or plastic history.")
        span = self.saturation_ratio - self.initial_ratio
        rate = self.hardening_ratio / span

        def strength(x):
            return G * (self.saturation_ratio - span * np.exp(-rate*x))

        trial = 2*G * DEV @ (e-pe)
        q = np.sqrt(1.5 * ((W * trial) @ trial))
        C = K*VOL + 2*G*DEV
        s = K*tr*ID + trial
        if q > strength(p):
            dl = brentq(lambda a: q - 3*G*a - strength(p+a), 0., q/(3*G), xtol=1.e-18)
            pe = pe + 1.5*dl/q * trial
            p = p + dl
            H = G * self.hardening_ratio * np.exp(-rate*p)
            s -= 3*G*dl/q * trial
            C -= 6*G**2*dl/q * DEV + 3*G*np.outer(
                trial/q, 3*G*W*trial/q) * (1/(3*G+H) - dl/q)
        derivative = K/G * self.pressure_slope * (1 + 4*tr/3) / np.cbrt(1+tr)**2
        s = s/d
        return self._response(s, (C-np.outer(s, derivative*ID))/d, np.r_[pe, p])
