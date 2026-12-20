# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent checks of local face tangents and requested serial LU."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("dolfinx")

from agentfem.backends._serial_direct import factorize
from agentfem.boundary_models._rounded_corner import RoundedCorner
from agentfem.boundary_models._soft_pressure import ExponentialPressureOverclosure
from agentfem.operators._profile_face import planar_response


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
        return planar_response(pair, points + dx, delta + dx, previous)

    force, jac, shear = evaluate(0.)
    np.testing.assert_array_equal(force[-1], 0.)
    assert (shear is None) == (slip is None)
    np.testing.assert_allclose(force[2] @ normals[2], 10., atol=1.e-11)
    for axis, dx in enumerate(1.e-6 * np.eye(2)):
        difference = (evaluate(dx)[0] - evaluate(-dx)[0]) / 2.e-6
        np.testing.assert_allclose(jac[:, :, axis], difference, rtol=2.e-7, atol=1.e-7)


def test_serial_mumps_keeps_unsymmetric_operator_and_reuses_factors():
    pytest.importorskip("mumps")
    from scipy.sparse import csr_array

    matrix = csr_array([[3., -2.], [.5, 4.]])
    factor = factorize(matrix, "mumps")
    for expected in (np.array([1., -2.]), np.array([2., 3.])):
        b = matrix @ expected
        np.testing.assert_allclose(factor.solve(b.copy()), expected, rtol=1.e-13)
    np.testing.assert_array_equal(matrix.toarray(), [[3., -2.], [.5, 4.]])
    with pytest.raises(ValueError, match="float64"):
        factorize(matrix.astype(np.float32), "mumps")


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
