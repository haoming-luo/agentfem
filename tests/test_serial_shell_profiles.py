# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks of local face tangents and portable face identity."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("dolfinx")


from agentfem.boundary_models._rounded_corner import RoundedCorner
from agentfem.boundary_models._soft_pressure import ExponentialPressureOverclosure
from agentfem.boundary_models.contact_friction import PenaltyCoulombFrictionLaw


def planar_response(pair, points, delta, previous):
    """Local traction and its unsymmetric derivative with respect to relative motion."""
    surface = pair.body.surface
    projected = surface.project(points)
    if not projected.all_valid:
        raise ValueError("Profile projection is nonunique.")
    n, gap = projected.normals, projected.signed_gaps
    t = np.column_stack((n[:, 1], -n[:, 0]))
    # The normal turns on the arc and outside the sharp backstop corner.
    # On each straight face the curvature vanishes.
    a, b = ((points - surface.center) @ np.asarray(surface.outward_axes).T).T
    radius = np.where((a > 0) & (b > 0), np.hypot(a, b), np.inf)
    if surface.backstop is not None:
        corner = (a < -surface.backstop) & (b > surface.radius)
        radius[corner] = gap[corner]
    clearance = pair.law.clearance
    penetration = np.maximum(1. - gap / clearance, 0.)
    scale = pair.law.pressure_at_touch / math.expm1(1.)
    exp = np.exp(penetration)
    pressure = scale * penetration * (exp - 1.)
    slope = -scale / clearance * (exp - 1. + penetration * exp)
    jac = (slope[:, None, None] * n[:, :, None] * n[:, None, :]
           + (pressure / radius)[:, None, None] * t[:, :, None] * t[:, None, :])
    force = pressure[:, None] * n
    shear = None
    if pair.friction is not None:
        mu, k = pair.friction.coefficient, pair.friction.tangential_penalty
        trial = previous + k * np.sum(t * delta, axis=1)
        limit = mu * pressure
        shear = np.clip(trial, -limit, limit)
        # dt/dx = -n (x) t / radius. Include transport of the tangent in
        # both the stick trial and the final vector traction.
        stick = k * (1. - np.sum(n * delta, axis=1) / radius)[:, None] * t
        slide = (np.sign(trial) * mu * slope)[:, None] * n
        ds = np.where((np.abs(trial) < limit)[:, None], stick, slide)
        jac += ((shear / radius)[:, None, None] * n[:, :, None] * t[:, None, :]
                - t[:, :, None] * ds[:, None, :])
        force -= shear[:, None] * t
    if not np.isfinite(force).all() or not np.isfinite(jac).all():
        raise ValueError("Nonfinite profile response.")
    return force, jac, shear


@pytest.mark.parametrize("slip", [None, .001, .58, -.58])
def test_profile_tangent(slip):
    # First and second faces, fillet, backstop, outer corner and open gap.
    points = np.array([[2.02, -.4], [-.4, 1.99], [1.2, 1.6], [-4.03, .1],
                       [-4.03, 2.04], [2.5, .2]])
    surface = RoundedCorner((0., 0.), ((1, 0), (0, 1)), 2., backstop=4.)
    law = ExponentialPressureOverclosure(.1, 10.)
    friction = None if slip is None else SimpleNamespace(coefficient=.15, tangential_penalty=40.)
    pair = SimpleNamespace(body=SimpleNamespace(surface=surface), law=law, friction=friction)
    normals = surface.project(points).normals
    delta = (slip or 0.) * normals[:, ::-1] * [1., -1.] + .003 * normals
    previous = np.full(len(points), .01)

    def evaluate(dx):
        projected = surface.project(points + dx)
        n = projected.normals
        t = n[:, ::-1] * [1., -1.]
        pressure = np.array([float(law.pressure(float(g))) for g in projected.signed_gaps])
        traction = pressure[:, None] * n
        if friction is not None:
            jumps = np.sum((delta + dx) * t, axis=1)
            values = [float(PenaltyCoulombFrictionLaw._planar_response(
                float(old), float(jump), float(p), friction.tangential_penalty, friction.coefficient,
            ).shear) for old, jump, p in zip(previous, jumps, pressure, strict=True)]
            traction -= np.asarray(values)[:, None] * t
        return traction

    force, jac, shear = planar_response(pair, points, delta, previous)
    np.testing.assert_allclose(force, evaluate(0.), atol=1.e-11)
    np.testing.assert_array_equal(force[-1], 0.)
    assert (shear is None) == (slip is None)
    np.testing.assert_allclose(force[2] @ normals[2], 10., atol=1.e-11)
    for axis, dx in enumerate(1.e-6 * np.eye(2)):
        difference = (evaluate(dx) - evaluate(-dx)) / 2.e-6
        np.testing.assert_allclose(jac[:, :, axis], difference, rtol=2.e-7, atol=1.e-7)


def test_reference_identity_preserves_geometry_rule_and_layout():
    from hashlib import sha256

    from agentfem.operators._spatial_shell import _face_identity

    cells = np.array([0, 0], dtype=np.int32)
    q = np.array([0, 1], dtype=np.int32)
    geom = (np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int32))
    rule = SimpleNamespace(points=np.array([[.25, .75], [.75, .25]]), weights=np.array([.5, .5]))

    def identity(order=q):
        return _face_identity(sha256(b"law"), cells, order, geom, rule)

    ref = identity()
    assert identity(q.astype(np.int64)) == ref
    assert identity(q[::-1]) != ref
    rule.weights[0] = np.nextafter(.5, 1.)
    assert identity() == ref
    rule.points[0, 0] += .001
    assert identity() != ref
    rule.points[0, 0] = .25
    geom[0][0, 0] = np.finfo(float).eps
    assert identity() != ref
