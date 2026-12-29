# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Pointwise opening history shared by interface evaluation and device batches."""

import numpy as np


def secant_damage(xp, maximum, peak, failure):
    # Clip the evaluation coordinate, not the history. Avoid division by a
    # vanishing opening on the elastic branch and retain exact endpoints.
    x = maximum.clip(peak, failure)
    denominator = (x * (failure - peak)).clip(np.finfo(float).tiny, None)
    softening = (failure * (x - peak) / denominator).clip(0., 1.)
    return xp.where(maximum <= peak, 0., xp.where(maximum >= failure, 1., softening))


def opening_trial(xp, opening, previous, peak, failure, stiffness, closure):
    """Leave accepted history intact, including during compressive contact."""
    positive = opening.clip(0., None)
    maximum = xp.maximum(previous, positive)
    damage = secant_damage(xp, maximum, peak, failure)
    tensile = (1. - damage) * stiffness
    traction = xp.where(opening < 0., closure * opening, tensile * opening)
    return maximum, damage, tensile, traction
