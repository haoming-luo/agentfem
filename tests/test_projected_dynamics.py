# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import ufl
from agentfem import dynamics, fields, mesh, operators


def space():
    domain = mesh.rectangle((0.0, 0.0), (1.0, 2.0), (2, 2), cell_type="quadrilateral")
    return fields.vector_unknown(domain, dim=2)


def pencil(u, a, b):
    return operators.from_ufl(
        (a * u.trial[0] * u.test[0] + b * u.trial[1] * u.test[1]) * ufl.dx, name="test"
    )


def test_indefinite_ritz_load_change_of_basis_and_scaling():
    u = space()
    for basis in (np.eye(2), [[1.0, 2.0], [3.0, -1.0]]):
        for force in (2.0, 4.0):
            answer = dynamics.projected_buckling(
                u,
                stiffness=pencil(u, 6.0, 9.0),
                geometric=pencil(u, -force, 1.0),
                basis=basis,
                normalize_at=0,
            )
            assert answer.load_factors[0] == pytest.approx(6.0 / force)
            assert answer.coefficients[0, 0] == 1.0
            assert (np.array(basis).T @ answer.coefficients)[1, 0] == pytest.approx(0.0)
            assert answer.residual_norms[0] < 1.0e-13
    pair = dynamics.projected_buckling(
        u, stiffness=pencil(u, 6.0, 9.0), geometric=pencil(u, -1.0, -3.0), basis=np.eye(2), modes=2
    )
    np.testing.assert_allclose(pair.load_factors, [3.0, 6.0])


def test_buckling_two_positive_load_scales_retain_both_verified_roots():
    u = space()
    # det(K + lambda KG) = 15/16 - (1+q) lambda + q lambda².
    q = 1.e-12
    K = operators.from_ufl(
        (ufl.inner(u.trial, u.test)
         + .25 * (u.trial[1] * u.test[0] + u.trial[0] * u.test[1])) * ufl.dx,
        name="coupled",
    )
    ans = dynamics.projected_buckling(
        u, stiffness=K, geometric=pencil(u, -1., -q), basis=np.eye(2), modes=2
    )
    large = (1. + q + np.sqrt((1. + q)**2 - 4.*q*15./16.)) / (2.*q)
    np.testing.assert_allclose(ans.load_factors, [(15./16.) / (q*large), large], rtol=1.e-12)
    assert max(ans.residual_norms) < 1.e-12


def test_rank_one_geometric_load_checks_only_requested_roots(monkeypatch):
    # The absent load direction is a zero reciprocal root. Emulate LAPACK
    # reporting it slightly positive, while its eigenvector is still exact.
    u = space()
    solve = dynamics._dense_eigh
    calls = []

    def rounded(a, b):
        calls.append(1)
        roots, vectors = solve(a, b)
        roots[0] = np.finfo(float).eps
        return roots, vectors

    monkeypatch.setattr(dynamics, "_dense_eigh", rounded)
    args = dict(stiffness=pencil(u, 6., 9.), geometric=pencil(u, -2., 0.), basis=np.eye(2))
    answer = dynamics.projected_buckling(u, **args)
    assert len(calls) == 1
    assert answer.load_factors[0] == pytest.approx(3.)
    assert answer.residual_norms[0] < 1.e-13
    with pytest.raises(ValueError, match="residual|Too few"):
        dynamics.projected_buckling(u, **args, modes=2)
    with pytest.raises(ValueError, match="positive definite"):
        dynamics.projected_buckling(u, **{**args, "stiffness": pencil(u, 6., -1.)})


def test_projected_buckling_rejects_bad_included_root(monkeypatch):
    u = space()
    solve = dynamics._dense_eigh

    def inaccurate(a, b):
        values, vectors = solve(a, b)
        values[-1] *= 1.01
        return values, vectors

    monkeypatch.setattr(dynamics, "_dense_eigh", inaccurate)
    with pytest.raises(ValueError, match="invalid relative residual"):
        dynamics.projected_buckling(
            u, stiffness=pencil(u, 6., 9.), geometric=pencil(u, -2., 0.), basis=np.eye(2)
        )


def test_invalid_ritz_spaces_and_tensile_pencil():
    u = space()
    for basis, force, msg in (
        ([[1.0, 0.0], [2.0, 0.0]], -1.0, "independent"),
        (np.eye(2), 1.0, "positive buckling"),
        (np.eye(2), -1.0, "vanishing"),
    ):
        with pytest.raises(ValueError, match=msg):
            dynamics.projected_buckling(
                u,
                stiffness=pencil(u, 6.0, 9.0),
                geometric=pencil(u, force, 1.0),
                basis=basis,
                normalize_at=1,
            )


def test_nodal_projection_requires_a_real_node_and_direction():
    u = space()
    u.value.interpolate(lambda x: np.vstack((x[1], x[0])))
    r = dynamics.nodal_projection(u, (1.0, 2.0), (3.0, -2.0))
    assert r @ u.value.x.array == pytest.approx(4.0)
    with pytest.raises(ValueError, match="one matching"):
        dynamics.nodal_projection(u, (0.999, 2.0), (3.0, -2.0))
    with pytest.raises(ValueError, match="nonzero"):
        dynamics.nodal_projection(u, (0.0, 0.0), (0.0, 0.0))


def test_accepted_sample_does_not_interpolate():
    times = [0.0, 0.2, 0.1 + 0.2]
    assert dynamics.at_station(times, [0.0, 4.0, 7.0], 0.3) == 7.0
    with pytest.raises(ValueError, match="one accepted"):
        dynamics.at_station(times, [0.0, 4.0, 7.0], 0.25)
    with pytest.raises(ValueError, match="one accepted"):
        dynamics.at_station(times, [0.0, 4.0, 7.0], 0.25, atol=0.1)


def test_finite_rigid_motion_nonzero_pivot():
    u = space()
    pose = dynamics.rigid_displacement(
        u, translation=(2.0, 1.0), rotation=np.pi / 2, reference_point=(1.0, 0.0)
    )
    r = dynamics.nodal_projection(u, (1.0, 2.0), (1.0, 0.0))
    assert r @ pose.x.array == pytest.approx(0.0)
    s = dynamics.nodal_projection(u, (1.0, 2.0), (0.0, 1.0))
    assert s @ pose.x.array == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="dimension"):
        dynamics.rigid_displacement(u, translation=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0))
