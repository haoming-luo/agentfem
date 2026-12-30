# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check a second model: a rectangle reflected across x=0, in N-mm-MPa."""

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
