# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a second model: a rectangle reflected across x=0, in N-mm-MPa."""

from itertools import permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI

from agentfem import constraints, mesh, results, spaces, units
from agentfem.verification import ReferenceScope


POINTS = np.array([[0., 0.], [2., 0.], [0., 1.], [2., 1.]])
TRI = np.array([[0, 1, 2], [2, 1, 3]])


@pytest.fixture
def space():
    grid = mesh.from_arrays(coordinates=POINTS, cells=TRI, cell_type="triangle", comm=MPI.COMM_SELF)
    return spaces.vector_space(grid)


def test_same_name_different_side_and_value(space):
    nodes = spaces.InputNodeMap(space, [3, 1, 2, 0])
    left = constraints.component_dirichlet(space, 0, lambda x: np.isclose(x[0], 0.), value=.003)
    right = constraints.component_dirichlet(space, 1, lambda x: np.isclose(x[0], 2.), value=-.05)
    assert nodes.support_record(right, times=[0, 1]) == {
        "positions": [[0, 1], [1, 1]], "values": [-.05, -.05]}
    assert nodes.support_record(left, times=[0, 1]) == {
        "positions": [[2, 0], [3, 0]], "values": [.003, .003]}
    with pytest.raises(ValueError, match="all input nodes"):
        spaces.InputNodeMap(space, [2, 0]).support_record(left, times=[0])
    with pytest.raises(ValueError, match="time grid"):
        nodes.support_record(left, times=[0, 0])


def test_nonsymmetric_piola_components_file_readback(tmp_path, space):
    nodes = spaces.InputNodeMap(space, np.arange(4))
    view = results.ReflectedP1View(POINTS, TRI, axis=0, comm=MPI.COMM_SELF)
    state = SimpleNamespace(u=fem.Function(space), v=fem.Function(space))
    state.u.x.array.reshape(-1, 2)[nodes.blocks] = POINTS * .01
    calls = []

    def stress(displacement):
        assert not displacement.flags.writeable
        np.testing.assert_array_equal(displacement.reshape(-1, 2)[nodes.blocks], POINTS * .01)
        calls.append(1)
        return np.array([[[0., 1.], [-2., 3.]], [[0., 4.], [-5., 6.]]])

    kw = dict(nodes=nodes, unit_system=units.n_mm_mpa())
    pairs = view.motion_fields(state, "U", "V", "P12", "P21", "P22",
                               first_piola=stress, stress_unit="kPa", **kw)
    assert calls == [1]
    assert [unit for _, unit in pairs] == ["mm", "mm/s", "kPa", "kPa", "kPa"]
    path = tmp_path / "test.xdmf"
    with results.UnifiedXDMFTimeSeries(path, deformation_scale=1.) as out:
        out.write_fields(0., *(f for f, _ in pairs))
    with h5py.File(path.with_suffix(".h5")) as f:
        frame = f["Frames/0000"]
        x = frame["Geometry"][:][f["Mesh/Topology"][:]].mean(axis=1)[:, 0]
        offset = np.where(np.abs(x) < 1., 0., 3.)
        for name, expected in (("P12", np.sign(x)*(1+offset)), ("P21", -np.sign(x)*(2+offset)),
                               ("P22", 3+offset)):
            np.testing.assert_array_equal(frame[f"Cell/{name}_kPa"][:].ravel(), 1000*expected)
    with pytest.raises(ValueError, match="known stress units"):
        view.motion_fields(state, "P12", first_piola=stress, stress_unit="mm", **kw)
    with pytest.raises(ValueError, match="first_piola"):
        view.motion_fields(state, "P12", **kw)
    with pytest.raises(ValueError, match="Choose"):
        view.motion_fields(state, "P31", **kw)


@pytest.mark.parametrize("requested", [
    *permutations(("U", "V", "P12")), ("V",), ("P12",), ("V", "P12"), ("P12", "V"),
])
@pytest.mark.parametrize("scale", [0., 2.])
def test_saved_fields_do_not_select_the_geometry(tmp_path, space, requested, scale):
    nodes = spaces.InputNodeMap(space, np.arange(4))
    view = results.ReflectedP1View(POINTS, TRI, axis=0, comm=MPI.COMM_SELF)
    state = SimpleNamespace(u=fem.Function(space), v=fem.Function(space))
    state.v.x.array.reshape(-1, 2)[:] = [100., -50.]
    path = tmp_path / "motion.xdmf"
    series = results.UnifiedXDMFTimeSeries(path, deformation_scale=scale)

    def display(info):
        state.u.x.array.reshape(-1, 2)[nodes.blocks] = POINTS * (.01 * info.time)
        return view.motion_fields(
            state, *requested, nodes=nodes, unit_system=units.n_mm_mpa(),
            first_piola=lambda u: np.ones((2, 2, 2)), stress_unit="MPa")

    request = series.frames(display)
    with series:
        for time in (0., 1.):
            request.write(SimpleNamespace(time=time))
    expected = {}
    if "U" in requested:
        expected.update(U="mm", UMAG="mm")
    if "V" in requested:
        expected["Velocity"] = "mm/s"
    if "P12" in requested:
        expected["P12_MPa"] = "MPa"
    registered = {}
    result = SimpleNamespace(fields={}, artifacts={}, metadata={"transient": {}},
                             add_field=lambda name, **kw: registered.update({name: kw["unit"]}),
                             add_artifact=lambda *args: None)
    request.attach_to(result)
    assert registered == expected
    with h5py.File(path.with_suffix(".h5")) as saved:
        assert saved.attrs["primary_field"] in expected
        assert bool(saved.attrs["warp_compatible"]) == ("U" in requested)
        X = saved["Mesh/ReferenceGeometry"][:]
        for i in (0, 1):
            frame = saved[f"Frames/{i:04d}"]
            # The prescribed dofs use exact integer corners; the exported
            # reference coordinates include mapping roundoff near zero.
            expected_u = np.rint(X) * (.01 * i)
            np.testing.assert_array_equal(frame["Geometry"][:], X + scale * expected_u)
            assert set(frame["Point"]) | set(frame["Cell"]) == set(expected)
            if "V" in requested:
                np.testing.assert_allclose(frame["Point/Velocity"][:, 1], -50.)
            if "P12" in requested:
                np.testing.assert_allclose(np.abs(frame["Cell/P12_MPa"][:]), 1.)


@pytest.mark.parametrize("bind_source", [False, True])
def test_motion_role_not_inferred_from_shape_or_label(tmp_path, space, bind_source):
    from agentfem import state

    source = fem.Function(space, name="travel") if bind_source else space
    motion = state.second_order_state(source, displacement_name="travel", velocity_name="rate")
    series = results.UnifiedXDMFTimeSeries(tmp_path / "rates.xdmf", deformation_scale=1.)
    with series:
        request = series.frames(lambda info: ((motion.v.value, "mm/s"), (motion.u.value, "mm")))
        request.write(SimpleNamespace(time=0.))
        assert request.units == ("mm", "mm/s")
        motion.v.value.name = motion.u.value.name
        with pytest.raises(ValueError, match="displacement role"):
            series.write_fields(1., motion.v.value)
        with pytest.raises(ValueError, match="requires a displacement"):
            series.write_fields(1., motion.u.value, geometry_displacement=motion.a.value)
        motion.v.value.name = "rate"
        request.write(SimpleNamespace(time=1.))
    with h5py.File(series.h5_path) as saved:
        assert len(saved["Frames"]) == 2


def test_no_silent_warp_without_a_displacement(tmp_path, space):
    view = results.ReflectedP1View(POINTS, TRI, axis=0, comm=MPI.COMM_SELF)
    velocity = view.nodal_vector(POINTS, name="Velocity")
    path = tmp_path / "wrong.xdmf"
    with pytest.raises(ValueError, match="non-displacement"):
        with results.UnifiedXDMFTimeSeries(path, deformation_scale=1.) as series:
            series.write_fields(0., velocity)
    assert not path.exists() and not path.with_suffix(".h5").exists()
    with pytest.raises(ValueError, match="non-displacement"):
        with results.UnifiedXDMFTimeSeries(path, deformation_scale=1.) as series:
            series.write_fields(0., fem.Function(space, name="Velocity"))
    with pytest.raises(ValueError, match="Undeclared"):
        with results.UnifiedXDMFTimeSeries(path, deformation_scale=1.) as series:
            raw = fem.Function(space, name="rate")
            series.frames(lambda info: ((raw, "mm/s"),)).write(SimpleNamespace(time=0.))
    assert not path.exists() and not path.with_suffix(".h5").exists()


def test_protocol_is_local_to_one_measurement():
    options = dict(source="analytic", domain="rectangle", inputs={"length_mm": 2.})
    probe = ReferenceScope(expected_fingerprint="sha256:"+"0"*64, **options)
    scope = ReferenceScope(expected_fingerprint=probe.fingerprint, **options)
    fixed = {"endpoint_mm": 1.}
    reading = dict(name="probe", observable="displacement", actual=0., expected=0.)
    match = scope.compare(**reading, protocol=fixed, required_protocol=fixed)
    other = scope.compare(**reading, protocol={"endpoint_mm": 1.01}, required_protocol=fixed)
    assert match.status == "passed"
    assert other.status == "inconclusive" and other.evidence["observed"]
    assert scope.compare(**reading).status == "passed"
    for invalid in (None, {}, {"opaque": object()}):
        with pytest.raises(ValueError):
            scope.compare(**reading, protocol=invalid, required_protocol=fixed)
