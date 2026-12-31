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
    for invalid in ([5., 1., 5.], np.nan, True, -1.):
        with pytest.raises(ValueError, match="scalars"):
            fracture.P1NormalBoundary.from_region(bottom, **options, start_distance=invalid)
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
    for missing in (None, "", " "):
        for key in ("position_unit", "time_unit"):
            both = expected | {key: missing}
            with pytest.raises(ValueError, match="units"):
                fracture.front_speed_protocol(both, required=both)


def test_capacity_does_not_identify_translation():
    from dolfinx.mesh import create_unit_interval
    temp = fields.temperature(create_unit_interval(MPI.COMM_SELF, 3))
    with pytest.raises(ValueError):
        LumpedMassOperator.assemble(temp.space, density=2.).translational_mass()


def test_observation_alias_is_local_to_station():
    class Step:
        completed_steps = 0
    from agentfem import results
    calls = []
    def read(step, time):
        calls.append(time)
        return len(calls)
    channel = results.HistoryRequest("sensor", read)
    group = results.history_group(lambda step, t, a, b: {"diff": a-b},
                                  units={"diff": "1"}, sources={"a": channel, "b": channel})
    step = Step()
    for i in range(2):
        step.completed_steps = i
        assert [h.evaluate_transient(step, float(i)) for h in group] == [0.]
    assert calls == [0., 1.]


def test_motion_scope_covers_initial_fields_and_staggered_drive():
    from agentfem import amplitudes, constraints, constitutive, elements, models, operators
    from agentfem import studies, units, verification
    x = np.array([[0., 0.], [1., 0.], [0., 1.]])
    cells = np.array([[0, 1, 2]])
    grid = mesh.from_arrays(coordinates=x, cells=cells, cell_type="triangle", comm=MPI.COMM_SELF)
    side = mesh.boundary(grid, lambda p: np.isclose(p[0], 0.))
    study = studies.dynamic_solid(dimension=2, assumption="plane_stress", method="explicit")
    model = models.create(mesh=grid, study=study, units=units.si())
    u = model.field(fields.displacement(grid, degree=1))
    nodes = spaces.InputNodeMap(u.space, np.arange(3))
    mat = constitutive.isotropic_elastic(young=10., poisson=.2, density=1.)
    model.material(mat)
    op = elements.PlaneStressTriangle(x, cells, constitutive.JaumannPlaneStress(mat),
                                      block_dofs=nodes.blocks)
    mass = model.lumped_mass(u)
    dt = .01
    pulse = 0.
    drive = amplitudes.Amplitude(name="test", value=lambda t: 0.,
        derivatives=(lambda t: pulse if t == dt/2 else 0.,), serializable=False)
    bc = model.constraint(constraints.time_dependent_component_dirichlet(
        u, component=0, on=side, amplitude=drive, explicit_rates="velocity_control"))
    residual = operators.IncrementalResidual(u, internal=op)
    step = model.step(target=u, mass=mass, residual=residual, dt=dt, steps=2, progress=False)
    def snapshot():
        return verification.ReferenceScope.for_prescribed_motion(
            model=model, step=step, nodes=nodes, mass=mass, support=bc, source="test",
            domain="triangle", expected_fingerprint="sha256:"+"0"*64,
            inputs={"side": "left"}, arrays={"x": x, "cells": cells}).fingerprint
    rest = snapshot()
    for key in ("u", "v", "a"):
        values = fields.unwrap(getattr(step.state, key)).x.array
        values[:] = .01
        assert snapshot() != rest
        values[:] = 0.
    assert snapshot() == rest
    pulse = 1.
    assert snapshot() != rest
    residual.external = lambda t: np.ones(6)
    with pytest.raises(ValueError, match="external"):
        snapshot()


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
