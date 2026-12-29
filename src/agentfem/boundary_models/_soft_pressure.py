# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Normal pressure and recoverable energy per area for exponential contact."""
from dataclasses import dataclass
from math import isfinite

import ufl


# Nearest binary64 to exp(1) - 1. The platform libm implementations of
# expm1(1.) disagree by one ULP, which changes precompiled UFL signatures.
_EXPM1_ONE = 1.7182818284590453


@dataclass(frozen=True)
class ExponentialPressureOverclosure:
    """Soft contact: zero pressure at clearance and prescribed pressure at zero gap."""

    clearance: float
    pressure_at_touch: float

    def __post_init__(self):
        if not all(isfinite(a) and a > 0 for a in (self.clearance,self.pressure_at_touch)):
            raise ValueError("Expected positive finite clearance and pressure at touch.")

    def pressure(self, gap):
        return exponential_pressure(gap,clearance=self.clearance,pressure_at_touch=self.pressure_at_touch)

    def stored_energy(self, gap):
        return exponential_normal_energy(gap,clearance=self.clearance,pressure_at_touch=self.pressure_at_touch)

    def summary(self):
        return dict(kind="exponential_pressure_overclosure",clearance=self.clearance,
                    pressure_at_touch=self.pressure_at_touch)


def _penetration(gap, clearance, pressure_at_touch):
    if not all(isfinite(a) and a > 0 for a in (clearance,pressure_at_touch)):
        raise ValueError("Expected positive clearance and pressure at touch.")
    return ufl.max_value(1-gap/clearance,0.)


def exponential_pressure(gap, *, clearance, pressure_at_touch):
    """Exterior-positive gap; pressure vanishes at and above clearance."""
    x = _penetration(gap, clearance, pressure_at_touch)
    return _pressure_from_penetration(x, pressure_at_touch)


def _pressure_from_penetration(x, pressure_at_touch):
    return (pressure_at_touch/_EXPM1_ONE)*x*(ufl.exp(x)-1)


def exponential_normal_energy(gap, *, clearance, pressure_at_touch):
    """Stored energy per reference contact area; minus its gap derivative is pressure."""
    x = _penetration(gap, clearance, pressure_at_touch)
    # The primitive begins at x³/3; the closed form subtracts nearly equal
    # numbers just as the faces enter contact.
    small = x**3*(1/3 + x*(1/8 + x*(1/30 + x/144)))
    integral = ufl.conditional(ufl.lt(x, 1e-2), small,
                               (x-1)*ufl.exp(x)+1-x*x/2)
    return clearance*pressure_at_touch/_EXPM1_ONE*integral
