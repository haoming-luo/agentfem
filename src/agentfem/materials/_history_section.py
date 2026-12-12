# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Local history-section candidate; no global shell admission is implied.

Reuse a three-dimensional small-strain material update at each section point.
All transverse stresses are solved, and the algorithmic tangent is condensed
before thickness integration. Every evaluation starts from fixed old history;
only the owning procedure may accept the returned trial history.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ..constitutive.plane_stress import _norm


# Engineering strains (11,22,12,33,23,13); work-conjugate physical stresses.
_BASIS = np.zeros((6, 3, 3))
for _i, (_a, _b) in enumerate(((0, 0), (1, 1), (0, 1), (2, 2), (1, 2), (0, 2))):
    _BASIS[_i, _a, _b] = 1. if _a == _b else .5
    _BASIS[_i, _b, _a] = _BASIS[_i, _a, _b]


@dataclass(frozen=True)
class SectionResponse:
    resultant: np.ndarray
    tangent: np.ndarray
    trial_states: tuple
    transverse_strains: np.ndarray
    stresses: np.ndarray
    z: np.ndarray
    weights: np.ndarray


def _plane_stress(material, in_plane, old, *, tolerance, maximum_iterations):
    strain = np.zeros(6)
    strain[:3] = in_plane

    def evaluate(value):
        response = material.update(np.einsum("a,aij->ij", value, _BASIS), deepcopy(old))
        stress = np.einsum("aij,ij->a", _BASIS, response.stress)
        tangent = np.einsum("aij,ijkl,bkl->ab", _BASIS,
                            response.algorithmic_tangent, _BASIS)
        if not np.isfinite(stress).all() or not np.isfinite(tangent).all():
            raise ValueError("Section material response must be finite.")
        return response, stress, tangent

    scale = None
    for _ in range(maximum_iterations):
        response, stress, tangent = evaluate(strain)
        if scale is None:
            scale = max(_norm(stress), np.finfo(float).eps*_norm(tangent), np.finfo(float).tiny)
        norm = _norm(stress[3:])
        if norm <= tolerance*scale:
            reduced = tangent[:3, :3] - tangent[:3, 3:] @ np.linalg.solve(
                tangent[3:, 3:], tangent[3:, :3])
            return stress[:3], reduced, deepcopy(response.state), strain[3:], response.stress
        correction = np.linalg.solve(tangent[3:, 3:], -stress[3:])
        for backtrack in range(20):
            candidate = strain.copy()
            candidate[3:] += correction * .5**backtrack
            _, candidate_stress, _ = evaluate(candidate)
            if _norm(candidate_stress[3:]) < norm:
                strain = candidate
                break
        else:
            raise RuntimeError("Section plane-stress line search failed; no history accepted.")
    raise RuntimeError("Section plane-stress iterations exhausted; no history accepted.")


def integrate_section(material, generalized_strain, *, thickness, points=5,
                      committed_states=None, offset=0., tolerance=1e-11,
                      maximum_iterations=30):
    """Integrate (N11,N22,N12,M11,M22,M12) and its 6x6 tangent.

    The input is (e11,e22,gamma12,k11,k22,2*k12), with strain(z)=e+z*k.
    Offset locates the section centre relative to the chosen reference surface.
    The caller owns units and material identity. This local, uniform-section
    kernel intentionally does not add transverse-shear or drilling stiffness.
    """
    strain = np.asarray(generalized_strain, dtype=float)
    if strain.shape != (6,) or not np.isfinite(strain).all():
        raise ValueError("Generalized section strain must have six finite components.")
    if (not np.isfinite([thickness, offset, tolerance]).all()
            or thickness <= 0 or tolerance <= 0):
        raise ValueError("Section thickness/tolerance must be positive; offset finite.")
    if (isinstance(points, bool) or not isinstance(points, (int, np.integer)) or points < 2
            or isinstance(maximum_iterations, bool)
            or not isinstance(maximum_iterations, (int, np.integer)) or maximum_iterations < 1):
        raise ValueError("Section quadrature and iteration counts must be positive integers (points >= 2).")
    old = (None,) * points if committed_states is None else tuple(committed_states)
    if len(old) != points:
        raise ValueError("Section history count differs from its quadrature rule.")
    abscissa, weights = np.polynomial.legendre.leggauss(points)
    z, weights = offset + thickness*.5*abscissa, thickness*.5*weights
    resultant, tangent = np.zeros(6), np.zeros((6, 6))
    states, transverse, stresses = [], [], []
    for position, weight, previous in zip(z, weights, old):
        basis = np.column_stack((np.eye(3), position*np.eye(3)))
        stress, stiffness, trial, normal, full = _plane_stress(
            material, basis @ strain, previous,
            tolerance=tolerance, maximum_iterations=maximum_iterations)
        resultant += weight * (basis.T @ stress)
        tangent += weight * (basis.T @ stiffness @ basis)
        states.append(trial)
        transverse.append(normal)
        stresses.append(full)
    return SectionResponse(resultant, tangent, tuple(states), np.asarray(transverse),
                           np.asarray(stresses), z, weights)


__all__ = ()
