# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""UFL pressure for a frictionless exponential normal interface."""
from math import expm1, isfinite

import ufl


def exponential_pressure(gap, *, clearance, pressure_at_touch):
    """Exterior-positive gap; pressure vanishes at and above clearance."""
    if not all(isfinite(a) and a > 0 for a in (clearance,pressure_at_touch)):
        raise ValueError("Expected positive clearance and pressure at touch.")
    x = ufl.max_value(1-gap/clearance,0.)
    return (pressure_at_touch/expm1(1.))*x*(ufl.exp(x)-1)
