# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Curved-cell probes: exact image versus the hull of geometry nodes."""
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, mesh, results


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("surface", [False, True])
def test_warped_tensor_cell_is_not_the_hull_of_its_nodes(degree, surface):
    # The top z=1+x*y (or the sheet z=x*y) passes below the diagonal
    # between opposite corners. Convex membership alone accepts an exterior site.
    axis = np.linspace(0., 1., degree + 1)

    def warp(t):
        x, y = t[:2]
        return np.array([x, y, x*y if surface else t[2]*(1. + x*y)])

    domain = mesh.mapped_grid(
        axes=(axis,) * (2 if surface else 3), mapping=warp, geometry_degree=degree,
        cell_type="quadrilateral" if surface else "hexahedron",
    )
    T = fields.temperature(domain, degree=degree)
    T.value.interpolate(lambda x: x[2])
    z = .25 if surface else 1.25
    sites = [(.5, .5, z), (.5, .5, z + .125), (.5, .5, z - .125)]
    info = results.sample_points(T, sites, missing="nan", return_info=True, padding=.5)
    np.testing.assert_array_equal(info.located, [True, False, not surface])
    np.testing.assert_allclose(np.ravel(info.values), [z, np.nan, np.nan if surface else z - .125],
                               rtol=0., atol=1.e-13)
    with pytest.raises(ValueError, match="AFM-POINT-OUTSIDE"):
        results.probe(T, at=sites[1])


def test_regular_and_warped_hex_sampling_is_independent_of_batch():
    # An affine brick next to a brick with a bilinear top. Keep the
    # backend's original affine readout, even for a combined point cloud.
    def warp(t):
        x, y, z = t
        return np.array([x, y, z * (1. + np.maximum(x - 1., 0.) * y)])

    domain = mesh.mapped_grid(axes=([0., 1., 2.], [0., 1.], [0., 1.]), mapping=warp,
                              cell_type="hexahedron", comm=MPI.COMM_SELF)
    T = fields.temperature(domain, degree=2)
    T.value.interpolate(lambda x: 273.15 + 100. * x[2])
    sites = [(0.15, .31, .95), (1.5, .5, 1.125), (1.5, .5, 1.375)]
    values = results.sample_points(T, sites, missing="nan")
    for x, val in zip(sites[:2], values[:2], strict=True):
        assert val == results.sample_points(T, [x]).item()
    np.testing.assert_allclose(values, [368.15, 385.65, np.nan], atol=2.e-12, rtol=0.)


def _strip(offset):
    # (x, eta) -> (x, eta + offset(x)). Two layers share eta = 1/2.
    domain = mesh.mapped_grid(
        axes=(np.linspace(0., 8., 17), np.linspace(0., 1., 5)),
        mapping=lambda p: np.array([p[0], p[1] + offset(p[0])]),
        geometry_degree=2, cell_type="quadrilateral",
    )
    field = fields.temperature(domain, degree=2)
    # Continuous, but extending either cell's polynomial across the seam is wrong.
    field.value.interpolate(lambda p: 1. + abs(p[1] - offset(p[0]) - .5))
    return field


@pytest.mark.parametrize("padding", [0., .5])
def test_quadratic_strip_membership_and_layer(padding):
    field = _strip(lambda x: x**2)
    x = np.array([.25, 3.25, 7.25])
    eta = np.array([-.01, 0., .02, .5, .6875, 1., 1.01])
    points = [(s, s**2 + r) for s in x for r in eta]
    info = results.sample_points(field, points, padding=padding, missing="nan", return_info=True)
    expected = np.tile(eta, len(x))
    inside = (expected >= 0.) & (expected <= 1.)
    np.testing.assert_array_equal(info.located, inside)
    assert np.isnan(info.values[~inside]).all()
    np.testing.assert_allclose(info.values[inside], 1. + abs(expected[inside] - .5),
                               atol=5.e-12, rtol=0.)


def test_true_boundary_beyond_all_geometry_nodes_in_each_probe():
    # The highest nodal y is 15/16. The curved top reaches y = 1 at x = 1/4.
    field = _strip(lambda x: -(x - .25)**2)
    site = (.25, 1.)
    assert results.probe(field, at=site, padding=0.) == pytest.approx(1.5)
    step = SimpleNamespace(solution_real=field.value, state=SimpleNamespace(u=field.value))
    history = results.dynamic_history("U", at=site, dimension=2, variables=("U",))[0]
    assert history.evaluate_transient(step, 0.) == pytest.approx(1.5)
    response = results.harmonic_probe_response("T", lambda _: (field, field), at=site)
    assert response.sample(step) == pytest.approx(1.5 + 1.5j)
    with pytest.raises(ValueError, match="could not locate"):
        results.probe(field, at=(.25, 1.01), padding=.5)


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_reuse_centered_inverse_for_fields_motion_and_harmonics(cell):
    # At s=t=1/8 the exact site, all geometry DOFs and the offset are dyadic.
    # Losing precision to a second inverse on global coordinates is avoidable.
    p = np.array((1/8, 27/512))
    def mapping(z):
        s, t = z[:2]
        return np.array((s, 5*s*s/8 + t/4 + 3*t*t/4))
    if cell == "triangle":
        ref = np.array([[0., 0.], [1., 0.], [0., 1.], [.5, .5], [0., .5], [.5, 0.]])
        domain = mesh.from_arrays(coordinates=mapping(ref.T).T, cells=np.arange(6)[None],
                                  cell_type=cell, geometry_degree=2, comm=MPI.COMM_SELF)
    else:
        domain = mesh.mapped_grid(axes=([0., .5, 1.], [0., .5, 1.]), cell_type=cell,
                                  mapping=mapping, geometry_degree=2, comm=MPI.COMM_SELF)
    T = fields.temperature(domain, degree=2)
    U = fields.displacement(domain, degree=2)
    T.value.interpolate(lambda x: x[1] + x[0]/8)
    U.value.interpolate(lambda x: np.array([x[1] + x[0]/8, x[0]**2 - x[1]]))
    step = SimpleNamespace(state=SimpleNamespace(u=U.value), solution_real=T.value)
    offset = 2.**28
    domain.geometry.x[:, :2] += offset
    at = tuple(p + offset)
    actual = results.sample_points({"T": T, "U": U}, [at])
    expected = 35/512
    np.testing.assert_allclose(actual["U"][0], [expected, -19/512], atol=1.e-14, rtol=0.)
    probe = results.probe_history("ux", field="U", at=at, component=0)
    harmonic = results.harmonic_probe_response("T", lambda _: (T, T), at=at).sample(step)
    np.testing.assert_allclose([actual["T"][0], probe.evaluate_transient(step, 0.),
                                harmonic.real, harmonic.imag], expected, atol=1.e-14, rtol=0.)


def test_roundoff_at_translated_boundary_is_not_a_physical_buffer():
    def offset(x):
        return .93 * (x - .23)**2 + .07

    field = _strip(offset)
    field.space.mesh.geometry.x[:, :2] += 1.e6
    x = np.array([.025, .25, .8])
    edge = 1.e6 + np.column_stack((x, offset(x)))
    points = np.vstack((edge, edge - (0., 1.e-7)))
    info = results.sample_points(field, points, missing="nan", return_info=True, padding=.5)
    np.testing.assert_array_equal(info.located, [True] * 3 + [False] * 3)
    np.testing.assert_allclose(info.values[:3], 1.5, atol=1.e-8, rtol=0.)


def test_curved_triangle_needs_both_barycentric_domain_and_round_trip():
    # Basix P2 ordering, surface z = x² above x + y <= 1.
    x, y = np.array([(0., 0.), (1., 0.), (0., 1.), (.5, .5), (0., .5), (.5, 0.)]).T
    domain = mesh.from_arrays(
        cells=np.arange(6)[None], coordinates=np.column_stack((x, y, x**2)),
        cell_type="triangle", geometry_degree=2, comm=MPI.COMM_SELF,
    )
    t = fields.temperature(domain, degree=2)
    t.value.interpolate(lambda p: p[0] + 2 * p[1])
    probe = results.sample_points(
        t, [(.25, .75, .0625), (.25, .8, .0625), (.25, .5, .07)],
        missing="nan", return_info=True,
    )
    np.testing.assert_array_equal(probe.located, [True, False, False])
    assert probe.values[0] == pytest.approx(1.75)


@pytest.mark.parametrize("method", ["spatial", "node"])
def test_motion_channels_share_only_station_geometry(monkeypatch, method):
    from dataclasses import replace
    from importlib import import_module
    from agentfem._transient_problems import _record_transient_history

    domain = mesh.rectangle((0., 0.), (1., 1.), (5, 4))
    u = fields.displacement(domain).value
    v, a = u.copy(), u.copy()
    at = (.4, .75)
    if method == "spatial":
        owner = import_module("agentfem.results.dynamic_history")
        method_name, selector = "_bind_spatial_point", {"at": at}
    else:
        nodes = mesh.nodal_selection(at=at)
        owner, method_name, selector = type(nodes), "bind", {"nodes": nodes}
    calls = []
    original = getattr(owner, method_name)

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(owner, method_name, record)
    requests = results.dynamic_history("station", dimension=2, **selector)
    step = SimpleNamespace(state=SimpleNamespace(u=u, v=v, a=a),
                           history_requests=requests, history_records=[])
    for frame, scale in enumerate((1., -.25, 0., 2.)):
        for i, f in enumerate((u, v, a), start=1):
            f.interpolate(lambda x, k=i*scale: k * np.array([2. * x[0], -x[1]]))
        _record_transient_history(step, frame)
        values = step.history_records[-1]
        for i, label in enumerate("UVA", start=1):
            prefix = f"station.{label}"
            xy = np.array([.8, -.75]) * i
            expected = [*(xy * scale), np.linalg.norm(xy * scale),
                        np.linalg.norm(xy) * max(1., scale)]
            np.testing.assert_allclose([values[prefix + c] for c in ("1", "2", "MAG", "MAX")],
                                       expected, atol=1.e-14, rtol=1.e-14)
    assert len(calls) == 1
    assert all(r._sampling == requests[0]._sampling for r in requests)
    moved = replace(requests[0], name="other", nodes=None, at=(.5, .5))
    assert moved.evaluate_transient(step, 3.) == pytest.approx(2.)
    assert requests[0].evaluate_transient(step, 3.) == pytest.approx(1.6)
    assert moved._sampling != requests[0]._sampling


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_rotated_serendipity_edge_moments_use_scalar_orientation(degree):
    from dolfinx import fem

    # The right cell is turned through 180 degrees. Its odd edge moments
    # change sign. A repeated scalar solution provides independent block DOFs.
    domain = mesh.from_arrays(
        coordinates=np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [2., 1.], [2., 0.]]),
        cells=np.array([[0, 1, 2, 3], [4, 3, 5, 1]]), cell_type="quadrilateral",
        comm=MPI.COMM_SELF,
    )
    vector = fem.Function(fem.functionspace(domain, ("S", degree, (2,))))
    step = SimpleNamespace(state=SimpleNamespace(u=vector))
    # No earlier solve/interpolation to prepare topology for this reader.
    uy = results.probe_history("uy", at=(1.25, .25), field="U", component=1)
    assert uy.evaluate_transient(step, 0.) == 0.
    scalar = fem.Function(fem.functionspace(domain, ("S", degree)))
    scalar.interpolate(lambda x: x[0]**2 + x[1] * (1. + x[0]))
    vector.x.array[::2] = scalar.x.array
    vector.x.array[1::2] = -2. * scalar.x.array
    sites = np.array([[.25, .75], [1.25, .25]])
    expected = sites[:, 0]**2 + sites[:, 1] * (1. + sites[:, 0])
    np.testing.assert_allclose(results.sample_points(vector, sites),
                               np.column_stack((expected, -2.*expected)), atol=3.e-13, rtol=0.)
    assert uy.evaluate_transient(step, 0.) == pytest.approx(-2.*expected[1], abs=3.e-13)
