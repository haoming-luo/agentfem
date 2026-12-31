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


@pytest.mark.parametrize("offset", [-2e-14, 1e-12])
def test_near_semicircle_uses_radius_preserving_tangent(offset):
    center = (0., offset)
    xy = mesh.circular_arc((-1., 0.), (1., 0.), center=center, divisions=8)
    assert np.sign(xy[4, 1]) == -np.sign(offset)
    np.testing.assert_allclose(np.linalg.norm(xy - center, axis=1), 1., rtol=2e-15)


def test_batched_nodal_selection_preserves_exact_radius_order_and_ownership():
    # Enough probes to use the indexed search on each owner, in reverse order.
    domain = mesh.rectangle((0., 0.), (1., 1.), (16, 16))
    u = fields.displacement(domain, degree=1)
    # Logical mesh coordinates can differ from tabulated coordinates at
    # roundoff level. Start from the actual bottom row on this partition.
    n = u.space.dofmap.index_map.size_local
    xy = u.space.tabulate_dof_coordinates()[:n, :2]
    bottom = np.concatenate(domain.comm.allgather(xy[np.isclose(xy[:, 1], 0.)]))
    points = bottom[np.argsort(-bottom[:, 0])]
    tol = 2.**-18
    V, ids = mesh.nodal_selection(at=points + [0., tol], tolerance=tol).bind(u)
    ids = np.asarray(ids)
    owned = ids >= 0
    np.testing.assert_array_equal(V.tabulate_dof_coordinates()[ids[owned], :2], points[owned])
    assert domain.comm.allreduce(int(owned.sum())) == 17
    # Inside an axis-aligned tolerance box but outside the radius.
    with pytest.raises(ValueError, match="global owner"):
        mesh.nodal_selection(at=points + [tol, tol], tolerance=tol).bind(u)
    with pytest.raises((ValueError, RuntimeError), match="same node"):
        mesh.nodal_selection(at=[[0., 0.], [0., tol / 2]], tolerance=tol).bind(u)


def test_box_is_not_a_substitute_for_radius():
    from agentfem._nodal import _match_nodes

    points = np.column_stack((np.arange(32), np.zeros((32, 2))))
    tol = 2.**-18
    _, counts = _match_nodes(points, points + [tol, 0., 0.], tol)
    np.testing.assert_array_equal(counts, np.ones(32))
    _, outside = _match_nodes(points, points + [0., 0., np.nextafter(tol, np.inf)], tol)
    assert not np.any(outside)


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


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="MPI only")
@pytest.mark.parametrize("mistake", ["load", "role", "point", "form"])
def test_nodal_actions_reject_rank_mismatch_before_assembly(mistake, monkeypatch):
    from agentfem.results import quantities

    grid = mesh.polyline([(0., 0.), (0., 1.), (0., 2.)], comm=MPI.COMM_WORLD)
    u = fields.vector_unknown(grid, dim=3)
    K = operators.planar_frame_operator(u.trial, u.test, rigidities=(10., 4., 2.))
    F = operators.planar_frame_load(u.test, at=(0., 1.), force=(1., 0.))
    at = (0., 1.)
    if mistake == "form":
        other = operators.planar_frame_operator(
            u.trial, u.test, theory="euler_bernoulli", rigidities=(10., 2.)
        )
        if grid.comm.rank == 0:
            K = other
    elif grid.comm.rank == 0:
        if mistake == "load":
            F = None
        elif mistake == "role":
            F = K
        else:
            at = (np.nan, 1.)
    monkeypatch.setattr(quantities, "_owned_loads", lambda *a: pytest.fail("started assembly"))
    with pytest.raises(ValueError, match="AFM-NODAL-ACTIONS"):
        results.nodal_actions(K, u, at=at, load=F)
