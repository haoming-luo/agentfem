# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""One search per set of sites, no implicit reuse across state changes."""
import numpy as np
import pytest
from dolfinx import geometry
from mpi4py import MPI

from agentfem import fields, mesh, results


def _fields():
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 3))
    p = fields.scalar_unknown(domain)
    u = fields.vector_unknown(domain, dim=2, degree=2)
    p.value.interpolate(lambda x: 4. + x[0] - x[1])
    u.value.interpolate(lambda x: np.vstack((x[0]**2, -x[1])))
    return {"pressure": p, "motion": u}


def test_shared_search_and_missing_masks(monkeypatch):
    group = _fields()
    points = np.array([[-1., 0.], [.5, .5], [1., 0.], [.25, .75], [1., 1.], [2., 2.]])
    oracle = {k: results.sample_points(v, points, missing="nan") for k, v in group.items()}
    calls = []
    build = geometry.bb_tree

    def count(*args, **kwargs):
        calls.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(geometry, "bb_tree", count)
    observed = results.sample_points(group, points, missing="nan", return_info=True)
    assert len(calls) == 1
    for k, report in observed.items():
        np.testing.assert_array_equal(report.values, oracle[k])
        np.testing.assert_array_equal(report.located, [0, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(report.finite, report.located)
    # No stale cache after a coordinate move. Values move with the mesh.
    group["pressure"].space.mesh.geometry.x[:, 0] += 2.
    now = results.sample_points(group, [[2.5, .5]])
    np.testing.assert_allclose(now["motion"], [[.25, -.5]])
    np.testing.assert_allclose(now["pressure"], [4.])
    assert len(calls) == 2


def test_shared_lookup_empty_and_invalid_fields():
    group = _fields()
    empty = results.sample_points(group, np.empty((0, 2)), return_info=True)
    assert empty["motion"].values.shape == (0, 2)
    assert empty["pressure"].values.shape == (0,)
    with pytest.raises(ValueError, match="components"):
        results.sample_points(group, [[.5, .5]], component=0)
    with pytest.raises(ValueError, match="same mesh"):
        results.sample_points({**group, "foreign": _fields()["pressure"]}, [[0., .2]])


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="MPI only")
def test_inconsistent_rank_layout_is_rejected_before_search():
    group = _fields()
    if MPI.COMM_WORLD.rank:
        group["velocity"] = group.pop("motion")
    with pytest.raises(ValueError, match="AFM-POINT-CONTRACT"):
        results.sample_points(group, [[.5, .5]])


def test_first_artifact_is_rejected_using_live_field_communicator():
    group = _fields()
    if MPI.COMM_WORLD.rank == 0:
        group["pressure"] = results.FieldResult(name="pressure", artifact="saved.xdmf")
    with pytest.raises(ValueError, match="rank 0: .*live field"):
        results.sample_points(group, [[.5, .5]])


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="MPI only")
def test_same_shape_different_spaces_rejected_before_search(monkeypatch):
    group = _fields()
    p2 = fields.scalar_unknown(group["pressure"].space.mesh, degree=2)
    if MPI.COMM_WORLD.rank:
        group["pressure"] = p2
    monkeypatch.setattr(geometry, "bb_tree", lambda *a, **kw: pytest.fail("started search"))
    with pytest.raises(ValueError, match="AFM-POINT-CONTRACT"):
        results.sample_points(group, [[.5, .5]])
