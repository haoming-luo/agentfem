# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Uniaxial plane sections with prescribed axial force and curvature."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import brentq

from ..constitutive import (J2LinearIsotropicHardening, J2TabulatedIsotropicHardening,
                            UniaxialPlasticState, update_uniaxial)

_J2 = (J2LinearIsotropicHardening, J2TabulatedIsotropicHardening)


def _scalar(value, name):
    x = np.asarray(value)
    if x.ndim or x.dtype.kind not in "iuf" or not isfinite(float(x)):
        raise ValueError(f"Expected a finite real scalar for {name}.")
    return float(x)


def rectangle_fibers(y_edges, z_edges, *, order=2):
    """Return y, z and area weights, z-major, for rectangular Gauss cells."""
    if type(order) is not int or order < 1:
        raise ValueError("Specify a positive quadrature order.")
    xi, w = np.polynomial.legendre.leggauss(order)

    def rule(edges):
        x = np.asarray(edges, dtype=float)
        if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
            raise ValueError("Specify finite, increasing cell edges.")
        h = np.diff(x)[:, None]/2
        return (x[:-1, None]+h*(1+xi)).ravel(), (h*w).ravel()

    y, wy = rule(y_edges)
    z, wz = rule(z_edges)
    return np.tile(y, len(z)), np.repeat(z, len(y)), np.outer(wz, wy).ravel()


@dataclass(frozen=True)
class FiberResponse:
    extension: float
    moment: float
    stress: np.ndarray
    state: tuple


class FiberSection:
    """Fiber groups sharing one axial strain and bending curvature.

    Each group is (ordinate, area, law). Use a J2 card or a batched
    law implementing initial(count) and trial(strain, committed).
    Batched history must support deepcopy: each trial gets a private copy
    and returns an independent snapshot. Multiple roots of softening sections
    are possible: provide a strain bracket isolating the desired branch.
    """

    def __init__(self, *groups):
        if not groups:
            raise ValueError("At least one fiber group is required.")
        points, weights, laws = [], [], []
        for ordinate, area, law in groups:
            z = np.asarray(ordinate, dtype=float)
            a = np.broadcast_to(np.asarray(area, dtype=float), z.shape)
            if (z.ndim != 1 or not len(z) or not np.isfinite(z).all()
                    or not np.isfinite(a).all() or not np.all(a > 0)):
                raise ValueError("Specify finite fiber coordinates and positive areas.")
            if not isinstance(law, _J2) and not all(
                    callable(getattr(law, attr, None)) for attr in ("initial", "trial")):
                raise TypeError("Use a uniaxial J2 material or a batched initial/trial law.")
            points.append(z)
            weights.append(a)
            laws.append((len(z), law))
        self.z = np.concatenate(points)
        self.area = np.concatenate(weights)
        self.z.setflags(write=False)
        self.area.setflags(write=False)
        self._laws = tuple(laws)

    def initial(self):
        return tuple(tuple(UniaxialPlasticState() for _ in range(n))
                     if isinstance(law, _J2) else deepcopy(law.initial(n))
                     for n, law in self._laws)

    def trial(self, extension, curvature, state):
        """Return candidate resultants at epsilon(z)=extension+curvature*z."""
        extension = _scalar(extension, "extension")
        curvature = _scalar(curvature, "curvature")
        strain = extension + curvature*self.z
        if not np.isfinite(strain).all():
            raise ValueError("Finite strain and curvature required.")
        stress = np.empty_like(strain)
        candidate = []
        i = 0
        for (n, law), old in zip(self._laws, state, strict=True):
            x = strain[i:i+n]
            if isinstance(law, _J2):
                values, updated = zip(*(update_uniaxial(e, law, s)
                                        for e, s in zip(x, old, strict=True)))
            else:
                # A law may update in place or return its own reusable buffer.
                values, updated = law.trial(x, deepcopy(old))
                updated = deepcopy(updated)
            if np.shape(values) != (n,) or not np.isfinite(values).all():
                raise ValueError("Expected one finite stress per fiber.")
            stress[i:i+n] = values
            candidate.append(updated)
            i += n
        return FiberResponse(extension, float((self.area*stress) @ self.z), stress, tuple(candidate))

    def equilibrate(self, curvature, axial, state, *, strain_bounds, force_atol):
        """Find axial extension with an explicitly bracketed force equilibrium."""
        axial = _scalar(axial, "axial force")
        lo, hi = (_scalar(bound, "strain bound") for bound in strain_bounds)
        force_atol = _scalar(force_atol, "force tolerance")
        if lo >= hi or force_atol <= 0:
            raise ValueError("Use increasing strain bounds and positive force tolerance.")

        def balance(e):
            return self.area @ self.trial(e, curvature, state).stress - axial

        extension = brentq(balance, lo, hi, xtol=1.e-14)
        response = self.trial(extension, curvature, state)
        if abs(self.area @ response.stress - axial) > force_atol:
            raise ArithmeticError("Section force not equilibrated; check for a discontinuity.")
        return response
