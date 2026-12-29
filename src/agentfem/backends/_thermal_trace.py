# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Serial sparse response to a uniform pressure and heat flux on one face."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ._conforming import _matrix, _vector
from ._serial_factor import factorize


@dataclass(frozen=True)
class FaceResponse:
    area: float
    normal: np.ndarray
    center: np.ndarray
    reference: float
    trace: np.ndarray
    expansion: np.ndarray
    compliance: float
    advance: object


def _thermal_response(capacity, conduction, fixed, surface):
    free = np.setdiff1d(np.arange(surface.size), fixed)
    if not np.any(surface[free]):
        raise ValueError("The exchange face must admit a free temperature.")

    # The history and face loads share one backward-Euler factorization.
    @lru_cache(maxsize=3)
    def prepare(dt):
        matrix = conduction + capacity / dt
        factor = factorize(matrix[free][:, free])
        lift = np.asarray(matrix[free][:, fixed].sum(axis=1)).ravel()
        flux = np.zeros_like(surface)
        flux[free] = factor.solve(surface[free])
        return factor, lift, flux

    def advance(state, boundary, dt):
        factor, lift, flux = prepare(dt)
        trial = np.full_like(surface, boundary)
        trial[free] = factor.solve((capacity @ state)[free] / dt - boundary * lift)
        return trial, flux

    return advance


def condense(
    *,
    area,
    normal,
    coords,
    reference,
    capacity,
    conduction,
    stiffness,
    coupling,
    load,
    flux,
    fixed,
    tdofs,
):
    surface = _vector(flux)
    trace = surface / area
    center = trace @ coords
    if not len(tdofs) or not np.isclose(trace.sum(), 1.0):
        raise ValueError("Require nodal temperature and a nonempty controlled face.")
    advance = _thermal_response(
        _matrix(capacity).tocsr(), _matrix(conduction).tocsr(), tdofs, surface
    )

    # Unit traction influence is the adjoint of the mean normal displacement.
    stiffness = _matrix(stiffness).tocsr()
    free = np.setdiff1d(np.arange(stiffness.shape[0]), fixed)
    if not free.size:
        raise ValueError("No free displacement DOFs.")
    traction = _vector(load)[free]
    influence = factorize(stiffness[free][:, free]).solve(traction)
    compliance = float(traction @ influence / area)
    if not np.isfinite(compliance) or compliance <= 0.0:
        raise ValueError("Face must have positive normal compliance.")
    if coupling is None:
        extension = np.zeros_like(trace)
    else:
        extension = (_matrix(coupling).tocsr()[free].T @ influence) / area
    return FaceResponse(
        area, normal, center, reference, trace, extension, compliance, advance
    )
