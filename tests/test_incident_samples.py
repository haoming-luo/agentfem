# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import ufl

from agentfem import fields, mesh, results


def test_one_sided_corner_or_explicit_average():
    domain = mesh.rectangle((0., 0.), (2., 1.), (2, 1), cell_type="quadrilateral")
    u = fields.displacement(domain).value
    u.interpolate(lambda x: np.vstack((np.abs(x[0]-1.), x[1])))
    du = ufl.grad(u)[0, 0]
    at = (1., 0.)
    sample = results.sample_cell_vertices
    with pytest.raises(ValueError, match="Multiple incident"):
        sample(du, at=at)
    traces = sample(du, at=at, reduction="all", expected_cells=2)
    np.testing.assert_allclose(sorted(traces), [-1., 1.])
    assert sample(du, at=at, cells=[1]) == pytest.approx(traces[1])
    assert sample(du, at=at, reduction="mean") == pytest.approx(0., abs=1.e-12)
    assert sample(du, at=(2., 0.)) == pytest.approx(1.)
    with pytest.raises(ValueError, match="Expected 3"):
        sample(du, at=at, expected_cells=3)
    with pytest.raises(ValueError, match="No selected"):
        sample(du, at=(.5, 0.))
    with pytest.raises(ValueError, match="distinct"):
        sample(du, at=at, cells=[1,1])


def test_curved_cell_and_vector_shape():
    domain = mesh.mapped_grid(axes=([0., .5, 1.], [0., .5, 1.]),
        mapping=lambda xy: np.array([xy[0],xy[1]+xy[0]**2]),
        geometry_degree=2, cell_type="quadrilateral")
    x = ufl.SpatialCoordinate(domain)
    np.testing.assert_allclose(results.sample_cell_vertices(x, at=(1., 2.)), [1.,2.])
    np.testing.assert_allclose(results.sample_cell_points(x, reference_points=[[.5,.5]]),
                               [[[.5,.75]]])
    with pytest.raises(ValueError):
        results.sample_cell_points(x, reference_points=[[.5]])
