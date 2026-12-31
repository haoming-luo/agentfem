# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A component view must never consume unrelated parent coefficients."""
from types import SimpleNamespace

import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI

from agentfem import fields, mesh, results


def _grid():
    return mesh.rectangle((0., 0.), (1., 1.), (2, 2), cell_type="triangle")


def _flow(domain):
    flow = fields.velocity_pressure(domain)
    flow.velocity.value.interpolate(lambda x: np.vstack((10. + x[0], 4. + x[1])))
    flow.pressure.value.interpolate(lambda x: -5. + x[0] + 2*x[1])
    flow.value.x.scatter_forward()
    return flow


def test_subfield_norms_and_extrema_ignore_siblings_and_ghosts():
    domain = _grid()
    flow = _flow(domain)
    pressure, velocity = flow.pressure, flow.velocity
    weights = fem.Function(flow.space)
    weights.x.array[:] = 91.
    weights.sub(1).interpolate(lambda x: 1. + x[0])
    # Exact nodal samples: P1 on a 3x3 lattice; P2 on the same triangles
    # adds edge midpoints and the four diagonal midpoints, a 5x5 lattice.
    x, y = np.mgrid[0:1:3j, 0:1:3j]
    p = -5. + x + 2*y
    a, b = np.mgrid[0:1:5j, 0:1:5j]
    speed2 = (10. + a)**2 + (4. + b)**2
    owned = flow.space.dofmap.index_map.size_local
    flow.value.x.array[owned:] = 999.
    assert fields.norm(pressure) == pytest.approx(np.linalg.norm(p))
    assert fields.dot(velocity, velocity) == pytest.approx(speed2.sum())
    assert fields.weighted_dot(pressure, weights.x.array) == pytest.approx(((1. + x)*p*p).sum())
    assert pressure.max_abs() == pytest.approx(5.)
    assert pressure.max_value() == pytest.approx(-2.)
    assert results.field_extrema(pressure)["minimum"] == pytest.approx(-5.)
    extrema = results.field_extrema(pressure, location=True)
    assert extrema["minimum_location"] == pytest.approx((0., 0.))
    assert extrema["maximum_location"] == pytest.approx((1., 1.))
    speed = results.field_extrema(velocity, magnitude=True, location=True)
    assert speed["maximum"] == pytest.approx(np.sqrt(speed2.max()))
    assert speed["maximum_location"] == pytest.approx((1., 1.))
    bad = weights.x.array if domain.comm.rank else np.array([])
    with pytest.raises(ValueError, match="parent DOFs"):
        fields.norm(pressure, weight=bad)


def test_assignment_pairs_physical_components_not_parent_indices():
    domain = _grid()
    flow = _flow(domain)
    fields.assign(flow.pressure, 7.)
    x, u = results.nodal_values(flow.velocity)
    np.testing.assert_allclose(u, x + [10., 4.])
    fields.assign(flow.velocity.value.sub(1), flow.velocity.value.sub(0))
    x, u = results.nodal_values(flow.velocity)
    np.testing.assert_allclose(u[:, 0], 10. + x[:, 0])
    np.testing.assert_allclose(u[:, 1], u[:, 0])
    standalone = fields.displacement(domain, degree=2)
    fields.assign(standalone, flow.velocity)
    x, v = results.nodal_values(standalone)
    np.testing.assert_allclose(v, 10. + x[:, [0, 0]])
    fields.assign(standalone.value.sub(0), -3.)
    flow.velocity.assign_from(standalone)
    x, u = results.nodal_values(flow.velocity)
    np.testing.assert_allclose(u[:, 0], -3.)
    np.testing.assert_allclose(u[:, 1], 10. + x[:, 0])
    np.testing.assert_allclose(results.nodal_values(flow.pressure)[1], 7.)


def test_incompatible_inputs_do_not_change_either_block():
    domain = _grid()
    flow = _flow(domain)
    before = flow.value.x.array.copy()
    for other in (flow.velocity, fields.temperature(domain, degree=2), fields.temperature(_grid())):
        with pytest.raises(ValueError, match="same mesh and finite element"):
            flow.pressure.assign_from(other)
        np.testing.assert_array_equal(flow.value.x.array, before)
    with pytest.raises(ValueError, match="same function space"):
        fields.assign(fields.temperature(domain), fields.temperature(domain))


def test_mixed_pressure_copy_and_algebra_are_detached():
    flow = _flow(_grid())
    view = fields.wrap(flow.pressure.value)
    copy = view.copy()
    updated = -view + 3.
    fields.assign(flow.pressure, 100.)
    for field, sign, offset in ((copy, 1., 0.), (updated, -1., 3.)):
        x, values = results.nodal_values(field)
        np.testing.assert_allclose(values[:, 0], sign*(-5. + x[:, 0] + 2*x[:, 1]) + offset)


def test_cell_pressure_and_vector_resultants_are_component_local():
    solid = fields.displacement_pressure(_grid())
    fields.assign(solid.pressure, 3.)
    fields.assign(solid.displacement, 2.)
    pressure = results.field_extrema(solid.pressure, location=True)
    assert pressure["entity_kind"] == "cell"
    assert pressure["maximum"] == pytest.approx(3.)
    for field, expected in ((solid.pressure, 8*3.), (solid.displacement, [25*2., 25*2.])):
        problem = SimpleNamespace(reaction_field=lambda name, source=field.value: source)
        np.testing.assert_allclose(results.reaction_resultant(problem), expected)


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="requires inconsistent rank inputs")
def test_inconsistent_subfield_copy_rejected_before_writing_or_collapsing():
    flow = _flow(_grid())
    before = flow.value.x.array.copy()
    source = flow.velocity if MPI.COMM_WORLD.rank == 0 else flow.pressure
    with pytest.raises(ValueError, match="across MPI ranks"):
        fields.assign(flow.pressure, source)
    np.testing.assert_array_equal(flow.value.x.array, before)
