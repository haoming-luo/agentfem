# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical traction and fixed-accepted-state Newton derivative for moving surfaces."""

from dataclasses import replace

import numpy as np

from .contact_friction import PenaltyCoulombFrictionLaw, TangentialContactRecord
from .contact_response import FrictionlessPenaltyContactLaw, _normal_response


def outer(a, b):
    return a[..., :, None] * b[..., None, :]


def _built_in_laws(pair):
    return (type(pair.law) is FrictionlessPenaltyContactLaw
            and (pair.friction is None or type(pair.friction) is PenaltyCoulombFrictionLaw))


def face_response(projector, x, position, old=None, *, tangent=True):
    """Work per reference area. x and position are physical, in the same frame."""
    pair = projector.pair
    local = x - position
    p, H, outside = projector.evaluate(local)
    n, g = p.normals, p.signed_gaps
    law = pair.friction
    # The explicit shell owns the quadrature order and the entire pending
    # row. Only built-in laws can use their internal point fields directly.
    aligned = not tangent and _built_in_laws(pair)
    gaps = np.where(outside, 0.0, g) if outside.any() else g
    if aligned:
        # ToolProjector has validated the projection; the shell requires a
        # positive scalar penalty and rejects invalid projections.
        penetration, pressure, energy = _normal_response(gaps, pair.law.penalty)
        active = penetration > 0.
        normal = pressure[:, None] * n
        if not (np.isfinite(energy).all() and np.isfinite(normal).all()):
            raise ValueError("Nonfinite contact energy or traction.")
    else:
        response = pair.law.evaluate(p if gaps is g else replace(p, signed_gaps=gaps))
        pressure = response.pressures
        active = response.active
        normal = response.contact_tractions_on_structure
    K = None
    if tangent:
        dp = -pair.law.penalty * n * active[:, None]
        K = outer(n, dp) + pressure[:, None, None] * H
    data = dict(
        x=x.copy(),
        local=local,
        closest=p.closest_points + position,
        normal=n,
        gap=g,
        outside=outside,
        pressure=pressure,
        traction=normal,
        facets=p.entity_ids if p.entity_ids is not None else np.full(len(x), -1),
    )
    if law is None:
        return data, K

    ids = None if aligned else np.arange(len(x))
    accepted = None
    if tangent:
        P = np.eye(3) - outer(n, n)
        D = P.copy()
    if old is None:
        delta = np.zeros_like(x)
    else:
        delta = local - old["local"]
        # Do not count flight before first touch as sliding. Linear gap
        # interpolation gives the active fraction for a closing increment.
        closing = (old["gap"] > 0) & active & ~old["outside"]
        i = np.flatnonzero(closing)
        den = old["gap"][i] - g[i]
        fraction = -g[i] / den
        # d(f P delta) = f P dx + (P delta) df + f (dP) delta.
        # Using the full delta in the second term spuriously adds normal
        # stiffness on first touch. The curvature term below uses f delta.
        if tangent:
            tangential = np.einsum("nij,nj->ni", P[i], delta[i])
            D[i] = (
                fraction[:, None, None] * P[i]
                - outer(tangential, n[i]) * (old["gap"][i] / den**2)[:, None, None]
            )
            D[old["outside"]] = 0.0
        delta[i] *= fraction[:, None]
        delta[old["outside"]] = 0.0
        a = old["elastic_slip"]
        m = np.where((old["pressure"] > 0)[:, None], old["normal"], n)
        previous = m, a, old["dissipation"], old["released"]
        accepted = previous if aligned else TangentialContactRecord(ids, *previous)
        # d[P delta]/dx, including curvature of the current tangent plane.
        # Minimal transport a' = a - (a.n)(m+n)/(1+m.n).
        c = 1.0 + np.sum(m * n, axis=1)
        if np.any(c < 1.0e-10):
            raise ValueError(f"{pair.name}: ambiguous friction transport after normal reversal.")
        if tangent:
            D -= np.sum(n * delta, axis=1)[:, None, None] * H + outer(n, delta) @ H
            beta = np.sum(a * n, axis=1) / c
            D -= beta[:, None, None] * H + outer((m + n) / c[:, None], a - beta[:, None] * m) @ H

    if aligned:
        data.update(law._aligned_trial(delta, n, active, pressure, accepted))
        data["traction"] = normal + data["friction"]
        return data, None

    shear = law.evaluate(
        point_ids=ids, normal_response=response, relative_displacement_increment=delta, accepted=accepted
    )
    rec = shear.record
    ft = shear.contact_tractions_on_structure
    if tangent:
        K[shear.sticking] -= law.tangential_penalty * D[shear.sticking]
    slide = shear.sliding
    if tangent and slide.any() and law.coefficient:
        trial = (rec.elastic_slips + shear.plastic_slip_increments)[slide]
        magnitude = np.linalg.norm(trial, axis=1)
        unit = trial / magnitude[:, None]
        K[slide] -= law.coefficient * (
            outer(unit, dp[slide])
            + (pressure[slide] / magnitude)[:, None, None] * ((np.eye(3) - outer(unit, unit)) @ D[slide])
        )
    data.update(
        traction=normal + ft,
        friction=ft,
        elastic_slip=rec.elastic_slips,
        sliding=slide,
        slip_increment=shear.plastic_slip_increments,
        dissipation=rec.cumulative_dissipation_densities,
        released=rec.cumulative_separation_release_densities,
    )
    return data, K
