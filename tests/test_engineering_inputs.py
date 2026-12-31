# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Small controls separate from the dynamic reference problem."""
import numpy as np
import pytest
from mpi4py import MPI

from agentfem import mesh, fields, fracture, spaces
from agentfem.operators.core import LumpedMassOperator


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("shuffle", [True, False])
def test_trace_and_mass(reverse, shuffle):
    points = np.array([[0.,0.],[1.,0.],[2.,0.],[0.,1.],[1.,1.],[2.,1.]])
    cells = np.array([[0,1,3],[3,1,4],[1,2,4],[4,2,5]])
    order = np.array([1,3,0,5,4,2]) if shuffle else np.arange(6)
    grid = mesh.from_arrays(coordinates=points[order], cells=np.argsort(order)[cells],
                            cell_type="triangle", comm=MPI.COMM_SELF)
    u = fields.displacement(grid, degree=1)
    bottom = mesh.boundary(grid, lambda x: np.isclose(x[1],0))
    options = dict(field=u, origin=(2 if reverse else 0, 0), direction=(-1 if reverse else 1,0),
                   normal=(0,1), law=fracture.ExponentialNormalLaw(peak_traction=7, peak_opening=.1))
    trace = fracture.P1NormalBoundary.from_region(bottom, **options, start_distance=1.)
    force = np.zeros(12)
    trace.add_to_vector(force, np.tile([0.,.1], 6))
    physical = force.reshape(6,2)[spaces.InputNodeMap(u.space, np.argsort(order)).blocks]
    expected = np.zeros_like(physical)
    active = [0, 1] if reverse else [1, 2]
    expected[active, 1] = 3.5
    np.testing.assert_allclose(physical, expected)
    with pytest.raises(ValueError, match="unique"):
        fracture.P1NormalBoundary.from_region(bottom, **options, start_distance=.3)
    with pytest.raises(ValueError):
        bottom.straight_path(origin=(0,0), direction=(0,1))
    mass = LumpedMassOperator.assemble(u.space, density=3.)
    assert mass.translational_mass() == pytest.approx(6.)
    different = mass.mass.copy()
    different[0] += 1.
    with pytest.raises(ValueError, match="Directional"):
        LumpedMassOperator(different, 1/different, u.space).translational_mass()


def test_wrong_interval_and_units():
    expected = dict(history='connected', sampling='events', method='fit', minimum_samples=3,
                    position_tolerance=0., advance_tolerance=0., position_unit='m',
                    time_unit='s', start_position=.002, end_position=.003)
    for change in (dict(start_position=.00199), dict(start_position=.001,end_position=.002),
                   dict(time_unit='ms')):
        p = fracture.front_speed_protocol(expected | change, required=expected)
        assert p['protocol'] != p['required_protocol']
    with pytest.raises(ValueError):
        fracture.front_speed_protocol({},required=expected)


def test_disconnected_trace_cannot_bridge_air():
    grid = mesh.from_arrays(
        coordinates=np.array([[0.,0.],[1.,0.],[0.,1.],[2.,0.],[3.,0.],[2.,1.]]),
        cells=np.array([[0,1,2],[3,4,5]]), cell_type="triangle", comm=MPI.COMM_SELF)
    bottom = mesh.boundary(grid, lambda x: np.isclose(x[1], 0.))
    with pytest.raises(ValueError, match="Disconnected"):
        bottom.straight_path(origin=(0., 0.), direction=(1., 0.))


def test_solid_mass_is_not_tripled():
    from dolfinx.mesh import create_unit_cube
    grid = create_unit_cube(MPI.COMM_SELF, 2, 2, 2)
    u = fields.displacement(grid, degree=1)
    mass = LumpedMassOperator.assemble(u.space, density=10.)
    assert mass.translational_mass() == pytest.approx(10.)
