# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent member mechanics: geometry, virtual work and section equilibrium."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import (
    constitutive,
    fields,
    mechanics,
    mesh,
    models,
    operators,
    results,
    studies,
    units,
)


def test_minor_arc_preserves_rounding_and_reverses():
    a, b = (0.0, 1.0), (1.001, 0.0)
    with pytest.raises(ValueError, match="center_tolerance"):
        mesh.circular_arc(a, b, center=(0.0, 0.0), divisions=4)
    with pytest.raises(ValueError, match="noncollinear"):
        mesh.circular_arc(a, b, center=(0.5005, 0.5), divisions=4)
    opts = dict(center=(0.0, 0.0), divisions=4, center_tolerance=0.001)
    xy = mesh.circular_arc(a, b, **opts)
    np.testing.assert_array_equal(xy[[0, -1]], [a, b])
    np.testing.assert_allclose(xy, mesh.circular_arc(b, a, **opts)[::-1])
    with pytest.raises(ValueError, match="zero-length"):
        mesh.polyline([b, b], comm=MPI.COMM_SELF)


def test_shared_joint_and_clamp():
    grid = mesh.polyline([(0.0, 0.0), (0.0, 2.0), (0.0, 4.0)], comm=MPI.COMM_WORLD)
    model = models.create(
        mesh=grid,
        study=studies.static_solid(dimension=2, assumption="plane_stress"),
        units=units.si(),
    )
    u = model.field(fields.vector_unknown(grid, name="frame", dim=3))
    model.fix(u, location=lambda x: np.isclose(x[1], 0.0), name="wall")
    K = operators.planar_frame_operator(
        u.trial, u.test, rigidities=(100.0, 8.0), theory="euler_bernoulli"
    )
    F = operators.planar_frame_load(u.test, at=(0.0, 2.0), force=(3.0, 0.0))
    model.step(target=u, K=K, F=F).solve()
    nodes = [(0.0, 0.0), (0.0, 2.0), (0.0, 4.0)]
    np.testing.assert_allclose(
        results.sample_points(u, nodes)[1:, 0], [1.0, 2.5], atol=1e-10
    )
    forces = results.nodal_actions(K, u, at=nodes, load=F)
    np.testing.assert_allclose(
        forces, [[-3.0, 0.0, 6.0], [0.0] * 3, [0.0] * 3], atol=1e-10
    )


@pytest.mark.parametrize("offset", [None, (0.0, 0.0, 2.0)])
@pytest.mark.parametrize("reverse", [False, True])
def test_inclined_member(offset, reverse):
    nodes = [(0.0, 0.0, 0.0), (3.0, 4.0, 0.0)]
    grid = mesh.polyline(nodes[::-1] if reverse else nodes, comm=MPI.COMM_SELF)
    u = fields.vector_unknown(grid, name="member", dim=6 if offset else 3)
    K = operators.axial_member_operator(
        u.trial, u.test, axial_rigidity=500.0, offset=offset
    )
    rows = u.value.x.array.reshape(2, -1)
    tip = np.isclose(u.space.tabulate_dof_coordinates()[:, 0], 3.0)
    rows[tip, :3] = [0.03, 0.04, 0.0]
    if offset:
        rows[tip, 4] = 0.01
    a, b = results.nodal_actions(K, u, at=nodes)
    np.testing.assert_allclose(a, -b, atol=1e-12)
    np.testing.assert_allclose(
        b[:3], np.array([0.6, 0.8, 0.0]) * (6.2 if offset else 5.0)
    )
    if offset:
        np.testing.assert_allclose(b[3:], np.cross(offset, b[:3]))


def test_uniform_radial_expansion():
    r, t, E, nu = 2.0, 0.3, 80.0, 0.2
    grid = mesh.polyline([(r, 0.0), (r, 3.0)], comm=MPI.COMM_SELF)
    u = fields.vector_unknown(grid, name="shell", dim=3)
    opts = dict(young=E, poisson=nu, axisymmetric=True, layer_radius=True)
    with pytest.raises(ValueError, match="layer radius"):
        operators.line_shell_operator(u.trial, u.test, thickness=4.0, **opts)
    K = operators.line_shell_operator(u.trial, u.test, thickness=t, **opts)
    u.value.x.array[::3] = 0.02
    C = E / (1 - nu**2)
    # Compare against direct thickness quadrature; check a nonzero Poisson reaction too.
    xi, w = np.polynomial.legendre.leggauss(3)
    hoop = C * 0.02 / (r + xi * t / 2)
    radial = 2 * np.pi * 3 * t / 2 * (w @ hoop)
    a, b = results.nodal_actions(K, u, at=[(r, 0.0), (r, 3.0)])
    assert a[0] + b[0] == pytest.approx(radial)
    assert b[1] == pytest.approx(2 * np.pi * nu * C * 0.02 * t)
    for side in (1, -1):
        s = results.line_shell_section(K, u, at=(r, 0.0), toward=(r, 3.0), layer=side)
        assert s.surface_stress[1] == pytest.approx(C * 0.02 / (r + side * t / 2))


@pytest.mark.parametrize("prescribed", [0.0, 0.2])
def test_generalized_section(prescribed):
    grid = mesh.rectangle((0.0, 0.0), (2.0, 1.0), (3, 3), comm=MPI.COMM_SELF)
    model = models.create(
        study=studies.static_solid(dimension=2, assumption="plane_strain"),
        mesh=grid,
        units=units.si(),
    )
    u = model.field(fields.displacement(grid, degree=2))
    model.material(
        constitutive.isotropic_elastic(young=600.0, poisson=0.21, density=1.0)
    )
    model.prescribe(
        u,
        np.array([prescribed, 0.0]),
        location=lambda x: np.isclose(x[0] + x[1], 0.0),
        name="origin",
    )
    model.fix(
        u,
        location=lambda x: np.isclose(x[0], 2.0) & np.isclose(x[1], 0.0),
        component=1,
        name="roller",
    )
    opts = dict(target=u, axial_force=3.0, moments=(-4.0, 1.0), about=(1.0, 0.5))
    if prescribed:
        u.value.x.array[:] = 1.0
        with pytest.raises(ValueError, match="Homogeneous"):
            mechanics.generalized_section.elastic_response(model, **opts)
        np.testing.assert_array_equal(u.value.x.array, 1.0)
        return
    r = mechanics.generalized_section.elastic_response(model, **opts)
    np.testing.assert_allclose(r.stiffness, np.diag([1200.0, 100.0, 400.0]), atol=1e-9)
    np.testing.assert_allclose(r.resultants, [3.0, -4.0, 1.0])
