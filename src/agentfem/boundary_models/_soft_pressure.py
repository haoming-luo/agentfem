# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Normal pressure and recoverable energy per area for exponential contact."""
from math import expm1, isfinite

import ufl


def _penetration(gap, clearance, pressure_at_touch):
    if not all(isfinite(a) and a > 0 for a in (clearance,pressure_at_touch)):
        raise ValueError("Expected positive clearance and pressure at touch.")
    return ufl.max_value(1-gap/clearance,0.)


def exponential_pressure(gap, *, clearance, pressure_at_touch):
    """Exterior-positive gap; pressure vanishes at and above clearance."""
    x = _penetration(gap, clearance, pressure_at_touch)
    return (pressure_at_touch/expm1(1.))*x*(ufl.exp(x)-1)


def exponential_normal_energy(gap, *, clearance, pressure_at_touch):
    """Stored energy per reference contact area; minus its gap derivative is pressure."""
    x = _penetration(gap, clearance, pressure_at_touch)
    # The primitive begins at x³/3; the closed form subtracts nearly equal
    # numbers just as the faces enter contact.
    small = x**3*(1/3 + x*(1/8 + x*(1/30 + x/144)))
    integral = ufl.conditional(ufl.lt(x, 1e-2), small,
                               (x-1)*ufl.exp(x)+1-x*x/2)
    return clearance*pressure_at_touch/expm1(1.)*integral
