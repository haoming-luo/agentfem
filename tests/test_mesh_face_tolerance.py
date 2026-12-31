# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Selecting a loading face must not depend on an unrelated coordinate origin."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import mesh


@pytest.mark.parametrize("dim", (2, 3))
@pytest.mark.parametrize("origin", ((0., 0.), (1.e7, 0.), (-1.e7, 0.), (1.e7, 1.e7)))
def test_thin_part_face_is_independent_of_translation(dim, origin):
    lower = np.array([*origin, 1.e7][:dim])
    upper = lower + np.array([2.e-3, 5.e-6, 1.e-3][:dim])
    create = mesh.rectangle if dim == 2 else mesh.cuboid
    domain = create(lower, upper, [4, 2, 2][:dim])
    def count(y, **kw):
        face = mesh.face(domain, axis="y", value=y, **kw)
        return domain.comm.allreduce(len(face.facets), op=MPI.SUM)

    expected = 4 if dim == 2 else 8
    assert count(lower[1]) == expected
    near = np.nextafter(lower[1], np.inf) if lower[1] else 5.e-13
    assert count(near) == expected
    assert count(near, tolerance=0.) == 0
    assert count(lower[1], tolerance=6.e-6) == (12 if dim == 2 else 40)
    edge = mesh.face(domain, axis=0, value=lower[0])
    if dim == 2:
        for side, target in (("min", lower), ("max", upper)):
            point = edge.extreme_vertex("y", side=side)
            assert point == (lower[0], target[1])
    else:
        with pytest.raises(ValueError, match="Ambiguous"):
            edge.extreme_vertex("y", side="min")


@pytest.mark.parametrize("height", [5.e-13, 5.e-6])
def test_axis_span_does_not_swallow_part(height):
    domain = mesh.rectangle([0., 0.], [1.e7, height], [4, 2])
    bottom = mesh.face(domain, axis=1, value=0.)
    assert domain.comm.allreduce(len(bottom.facets), op=MPI.SUM) == 4


@pytest.mark.parametrize("invalid", [float("inf"), float("nan"), -1.e-9])
def test_bad_tolerance_cannot_select_a_load_surface(invalid):
    domain = mesh.rectangle([0., 0.], [1., 1.], [4, 2])
    with pytest.raises(ValueError, match="tolerance"):
        mesh.face(domain, axis=0, value=0., tolerance=invalid)
