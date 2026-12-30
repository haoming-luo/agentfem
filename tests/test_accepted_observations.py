# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small independent controls for the added public operations."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, fracture, mesh, operators, provenance, results, spaces, verification


def test_reference_gate_on_spring():
    loads = np.array([0., 1., 2.])
    expected = provenance.content_fingerprint({
        "k": 4., "arrays": provenance.scientific_input_manifest({"f": loads})["fingerprint"],
    })

    def bind(k):
        return verification.ReferenceScope(
            source="F/k", domain="fixed spring", inputs={"k": k}, arrays={"f": loads},
            expected_fingerprint=expected,
        )

    def check(scope, value):
        return scope.compare(name="deflection", observable="u", actual=value, expected=.5).status

    ref = bind(4.)
    assert check(ref, .5) == "passed"
    assert check(ref, .45) == "failed"
    assert check(ref, None) == "inconclusive"
    assert check(bind(5.), .5) == "inconclusive"
    loads[-1] = 3.
    assert check(bind(4.), .5) == "inconclusive"
    assert check(ref, .5) == "passed"
    loads[-1] = np.nan
    with pytest.raises(ValueError):
        bind(4.)


def test_input_receipts_stay_consistent_when_edited_for_the_next_run():
    model = {"parts": [{"stiffness": 4.}]}
    arrays = {"force": np.arange(3.)}
    expected = provenance.content_fingerprint(
        {**model, "arrays": provenance.scientific_input_manifest(arrays)["fingerprint"]})
    ref = verification.ReferenceScope(source="F/k", domain="fixed spring",
                                      inputs=model, arrays=arrays, expected_fingerprint=expected)
    model["parts"][0]["stiffness"] = 10.
    ref.inputs["parts"][0]["stiffness"] = 12.
    ref.arrays["force"]["sha256"] = "changed"
    assert ref.inputs["parts"] == [{"stiffness": 4.}]
    assert provenance.content_fingerprint(ref.arrays) == provenance.content_fingerprint(
        provenance.scientific_input_manifest(arrays)["record"])
    assert ref.applicable and provenance.content_fingerprint(ref.inputs) == expected
    for invalid in ({"material": {"kind": "opaque"}}, {1: "ambiguous"}, {"arrays": 2}):
        with pytest.raises(ValueError):
            verification.ReferenceScope(source="F/k", domain="fixed spring",
                                        inputs=invalid, expected_fingerprint=expected)


def test_gap_reclosure_and_rejected_trial():
    path = fracture.SegmentArrival([2., 3., 5., 6., 7.], threshold=1.)
    path.update([0., 1., 1., 0.], step=1)
    path.update([1., 0., 0., 0.], step=2)
    path.update([0., 0., 0., 0.], step=3)
    path.begin([0., 0., 0., 1.], step=4)
    with pytest.raises(ValueError):
        path.connected_history([0., .2, .25, .6])
    path.rollback()
    np.testing.assert_array_equal(path.connected_history([0., .2, .25, .6]).values, [2, 2, 6, 6])
    with pytest.raises(ValueError):
        path.connected_history([0., .25, .6])
    for invalid in ([0., .2, .2, .6], [0., np.nan, .25, .6], np.ma.array([0., .2, .25, .6])):
        with pytest.raises(ValueError):
            path.connected_history(invalid)
    path.update([1., 1., 1., 1.], step=5)
    with pytest.raises(ValueError, match="complete clock"):
        path.connected_history(np.arange(6.))


@pytest.mark.parametrize("axis", [0, 1])
def test_shear_parity_and_nodal_order(axis):
    X, tri = np.array([[0., 0.], [2., 0.], [0., 1.]]), np.array([[0, 1, 2]])
    view = results.ReflectedP1View(X, tri, axis=axis, comm=MPI.COMM_SELF)
    P = np.array([[[10., -3.], [7., 40.]]])
    for ij, answer in [((0, 1), [-1.5, 1.5]), ((1, 0), [3.5, -3.5]), ((1, 1), [20., 20.])]:
        f = view.tensor_component(P, component=ij, name="P", scale=.5)
        np.testing.assert_array_equal(f.x.array, np.asarray(answer)[view.domain.topology.original_cell_index])
    with pytest.raises(ValueError):
        view.tensor_component(P, component=(0, 2), name="bad")
    grid = mesh.from_arrays(coordinates=X, cells=tri, cell_type="triangle", comm=MPI.COMM_SELF)
    u = fields.displacement(grid, degree=1)
    nodes = spaces.InputNodeMap(u.space, [2, 0, 2])
    u.value.x.array[:] = np.arange(6)
    raw = nodes.dof_values(u)
    assert not raw.flags.writeable
    np.testing.assert_array_equal(raw, np.arange(6))
    np.testing.assert_array_equal(nodes.values(u), raw.reshape(-1, 2)[nodes.blocks])
    with pytest.raises(ValueError):
        raw.setflags(write=True)
    u.value.x.array[:] += 1.
    np.testing.assert_array_equal(raw, np.arange(6) + 1.)

    class Spring:
        def internal(self, old, new):
            return new.copy()

        def commit(self):
            pass

        def rollback(self):
            pass

    class Gauge:
        def __init__(self, factor):
            self.factor = factor

        def add_to_vector(self, vector, trial):
            scratch[:] = self.factor * trial
            return scratch

    scratch = np.empty_like(raw)
    a, b = Gauge(2), Gauge(3)
    force = operators.IncrementalResidual(u, internal=Spring(), boundaries=(b, a))
    force.update_time(.1)
    force.assemble_vector()
    with pytest.raises(RuntimeError):
        force.samples_for(a)
    force.commit()
    np.testing.assert_array_equal(force.samples_for(a), 2 * raw)
    np.testing.assert_array_equal(force.samples_for(b), 3 * raw)
    assert not force.samples_for(a).flags.writeable
    with pytest.raises(ValueError):
        force.samples_for(a).setflags(write=True)
    old = force.samples_for(a)
    u.value.x.array[:] = -1.
    force.assemble_vector()
    np.testing.assert_array_equal(force.samples_for(a), old)
    force.rollback()
    np.testing.assert_array_equal(force.samples_for(a), old)
    with pytest.raises(ValueError):
        force.samples_for(Gauge(2))
    ambiguous = operators.IncrementalResidual(u, internal=Spring(), boundaries=(a, a))
    with pytest.raises(ValueError, match="exactly once"):
        ambiguous.samples_for(a)
