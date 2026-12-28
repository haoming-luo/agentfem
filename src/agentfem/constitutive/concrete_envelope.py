# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Monotone uniaxial concrete envelope with degraded unloading; no cyclic law."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, kw_only=True)
class ConcreteEnvelope:
    """Parabolic compression then linear softening; linear tension then cracking.

    Use positive strengths and peak strain magnitude; compressive stress is
    negative. Softening is the descending compressive slope divided by fc.
    Tension vanishes at tension_factor times the elastic cracking strain.
    Parameters can be per-fiber arrays. No crack-band regularization.
    """

    fc: object
    peak_strain: object
    ft: object
    softening: object
    tension_factor: float
    residual_strength: object = 0.

    def initial(self, count):
        fc, e0, ft, slope, factor, floor = self._data(count)
        if (not all(np.isfinite(a).all() for a in (fc, e0, ft, slope, factor, floor))
                or np.any((fc <= 0) | (e0 <= 0) | (ft <= 0) | (slope < 0)
                          | (factor <= 1) | (floor < 0) | (floor > fc))):
            raise ValueError("Invalid concrete strengths, strain or envelope slopes.")
        return np.zeros((2, count))

    def _data(self, count):
        return tuple(np.broadcast_to(np.asarray(x, dtype=float), (count,))
                     for x in (self.fc, self.peak_strain, self.ft, self.softening,
                               self.tension_factor, self.residual_strength))

    def trial(self, strain, state):
        """Return stress and candidate [minimum strain, maximum opening] history."""
        strain = np.asarray(strain, dtype=float)
        if (strain.ndim != 1 or np.shape(state) != (2, strain.size)
                or not np.isfinite(strain).all() or not np.isfinite(state).all()
                or np.any(state[0] > 0) or np.any(state[1] < 0)):
            raise ValueError("Expected finite strains and matching compression/opening history.")
        fc, e0, ft, slope, factor, floor = self._data(len(strain))
        low = np.minimum(state[0], strain)
        x = low / e0
        sigma_min = np.where(x >= -1., fc*x*(2+x), -np.maximum(floor, fc*(1+slope*(low+e0))))
        modulus = 2*fc/e0
        unload = modulus*(1-x*x/(1-x+x*x))
        residual = low-sigma_min/unload
        opening = np.maximum(0., strain-residual)
        peak = np.maximum(state[1], opening)
        strength = ft*np.clip(1+residual/e0, 0., 1.)
        secant = np.clip((factor-peak*modulus/ft)/(factor-1.), 0., 1.)
        tension = strength*secant*opening/np.maximum(peak, ft/modulus)
        compression = sigma_min+unload*(strain-low)
        return np.where(strain <= residual, compression, tension), np.array([low, peak])
