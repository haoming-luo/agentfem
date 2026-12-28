# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Local small-strain Lemaitre-type ductile damage with prescribed temperature."""
from dataclasses import dataclass, replace

import numpy as np

from ..materials.properties import TemperaturePropertyTable
from ._invariant_material import DEV, ID, VOL, W, InvariantMaterial, moduli
from .small_strain_user_material import small_strain_tangent_convention
from .user_material import MaterialStateSchema, MaterialStateVariable


@dataclass(frozen=True, kw_only=True, eq=False)
class ThermalLemaitreDamage(InvariantMaterial):
    """J2 plastic flow, linear hardening and scalar damage before rupture.

    Supply stress at one fixed total uniaxial strain for the undamaged
    material, and secant thermal expansion, as absolute-temperature tables.
    The two reference temperatures may differ. No extrapolation, softening
    regularization, heat equation or post-critical response is assumed.
    """
    young: float
    poisson: float
    yield_stress: float
    hardening_strain: float
    hardening_stress: TemperaturePropertyTable
    secant_expansion: TemperaturePropertyTable
    reference_temperature: float
    expansion_reference_temperature: float
    critical_damage: float
    rupture_strain: float
    damage_threshold: float = 0.
    stress_unit: str = "Pa"
    name = "Temperature-dependent Lemaitre-type damage"
    requires_temperature = True
    tangent_convention = replace(small_strain_tangent_convention(), symmetric=False)
    state_schema = MaterialStateSchema("thermal_ductile_damage", (
        MaterialStateVariable("PLASTIC", shape=(6,), unit="1"),
        MaterialStateVariable("P", unit="1"), MaterialStateVariable("R", unit="1"),
        MaterialStateVariable("D", unit="1")), version="1")

    def __post_init__(self):
        # Record the actual knots in the same parameter schema used for
        # restart identity. Do not share writable arrays with the caller.
        extra = [("reference_temperature", self.reference_temperature, "K"),
                 ("expansion_reference_temperature", self.expansion_reference_temperature, "K")]
        for key, unit in (("hardening_stress", self.stress_unit), ("secant_expansion", "1/K")):
            table = getattr(self, key)
            if not isinstance(table, TemperaturePropertyTable):
                raise TypeError(f"{key} must be a TemperaturePropertyTable.")
            if table.unit != unit or table.extrapolation != "error":
                raise ValueError(f"{key} requires unit={unit!r} and extrapolation='error'.")
            table = replace(table, temperatures=table.temperatures.copy(), values=table.values.copy())
            table.temperatures.flags.writeable = table.values.flags.writeable = False
            object.__setattr__(self, key, table)
            for i, (kelvin, value) in enumerate(zip(table.temperatures, table.values)):
                extra.extend(((f"{key}_T{i}", kelvin, "K"), (f"{key}_{i}", value, unit)))
        self._define(("young", "yield_stress"),
                     ("poisson", "hardening_strain", "critical_damage", "rupture_strain",
                      "damage_threshold"), extra=extra)
        moduli(self.young, self.poisson)
        if not 0 < self.critical_damage < 1 or not 0 <= self.damage_threshold < self.rupture_strain:
            raise ValueError("Require 0 < critical_damage < 1 and 0 <= damage_threshold < rupture_strain.")
        if self.yield_stress <= 0 or np.min(self.hardening_stress.values) < self.yield_stress:
            raise ValueError("Require a positive yield stress and non-negative hardening.")
        if self.hardening_strain - np.max(self.hardening_stress.values)/self.young < self.rupture_strain:
            raise ValueError("The hardening segment must cover rupture_strain at all temperatures.")
        if self.expansion_reference_temperature <= 0:
            raise ValueError("Expansion reference temperature must use absolute kelvin.")
        self.hardening_stress(self.reference_temperature)
        self.secant_expansion(self.reference_temperature)

    def thermal_strain(self, temperature):
        """Free linear expansion relative to the stress-free reference, in K."""
        ref, base = self.reference_temperature, self.expansion_reference_temperature
        return self.secant_expansion(temperature)*(temperature-base) - self.secant_expansion(ref)*(ref-base)

    def update(self, point):
        strain = self._strain(point, thermal=True)
        if point.temperature is None:
            raise ValueError("ThermalLemaitreDamage requires a temperature in kelvin.")
        end = self.hardening_stress(point.temperature)
        limit = self.hardening_strain - end/self.young
        y = self.yield_stress
        hardening = (end-y)/limit
        bulk, shear = moduli(self.young, self.poisson)
        pe = point.state_old[:6]
        p, r, damage = point.state_old[6:]
        if (abs(ID @ pe) > 1.e-12 or not 0 <= r <= p or r > limit
                or not 0 <= damage < self.critical_damage):
            raise ValueError("Invalid plastic state or damage outside pre-critical domain.")
        elastic = strain - self.thermal_strain(point.temperature)*ID - pe
        mean, dev = bulk*(ID @ elastic), 2*shear*(DEV @ elastic)
        q = np.sqrt(1.5*((W*dev) @ dev))
        tangent = bulk*VOL + 2*shear*DEV
        grad_damage = np.zeros(6)
        if q > y + hardening*r:
            # Staggered update: plastic return at the old intact fraction,
            # then damage at the new effective stress and fixed temperature.
            slope = hardening*(1-damage)
            denom = 3*shear + slope
            dp = (q-y-hardening*r)/denom
            dq = 3*shear*(W*dev)/q
            pe = pe + 1.5*dp*dev/q
            r += (1-damage)*dp
            if r > limit:
                raise ValueError("Plastic hardening segment exhausted.")
            active = dp - max(self.damage_threshold-p, 0.)
            p += dp
            if active > 0:
                # Integral of the squared linear hardening stress over the
                # damage calibration interval, divided by critical damage.
                lo = y + hardening*self.damage_threshold
                hi = y + hardening*self.rupture_strain
                s0 = (self.rupture_strain-self.damage_threshold)*(lo*lo+lo*hi+hi*hi)/(3*self.critical_damage)
                a, b = 2*(1+self.poisson)/3, 3*(1-2*self.poisson)
                strength = y + hardening*r
                rate = (a*strength**2+b*mean**2)/s0
                damage += active*rate
                if damage >= self.critical_damage:
                    raise ValueError("Critical damage reached: no post-rupture response is defined.")
                grad_damage = (rate*dq/denom + 2*active/s0*(
                    a*strength*slope*dq/denom + b*mean*bulk*ID))
            tangent -= 3*shear*(2*shear*dp/q*DEV + np.outer(dev, dq)*(1/denom-dp/q)/q)
            dev *= 1 - 3*shear*dp/q
        effective = mean*ID + dev
        return self._response((1-damage)*effective,
                              (1-damage)*tangent - np.outer(effective, grad_damage),
                              np.r_[pe, p, r, damage])
