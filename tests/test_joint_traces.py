# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Matching traces, conjugate loads and rigid translation invariance."""

import numpy as np
import pytest
import ufl
from basix.ufl import element
from mpi4py import MPI

from agentfem import fields, interfaces, mesh, models, operators, results, studies


def _case(d=2, *, fixed="negative", normal_expansion=.1):
    if d == 2:
        g = mesh.from_arrays(
            cells=np.array([[0, 1]]), coordinates=np.array([[0., 0.], [2., 0.]]),
            coordinate_element=ufl.Mesh(element("Lagrange", "interval", 1, shape=(d,))),
            comm=MPI.COMM_SELF,
        )
        tangent = np.array([1., 0.])
    else:
        g = mesh.mapped_grid(axes=(np.array([0., 2.]), np.array([0., 1.])),
                             mapping=lambda x: np.vstack((x, 0.*x[0])),
                             cell_type="quadrilateral", comm=MPI.COMM_SELF)
        tangent = np.array([.6, .8, 0.])
    study = studies.static_solid(dimension=d, assumption="plane_stress" if d == 2 else None)
    model = models.create(study=study, mesh=g)
    pair = model.field(fields.vector_unknown(g, name="Pair", dim=2*d))
    first = 0 if fixed == "negative" else d
    model.fix(pair, location=lambda x: np.ones(x.shape[1], dtype=bool),
              components=tuple(range(first, first+d)))
    law = interfaces.elastic_cohesive(normal_stiffness=120., tangential_stiffness=13.,
                                     second_tangential_stiffness=7.)
    joint = operators.elastic_joint(pair, law, normal=np.eye(d)[-1],
                                   tangent=tangent, normal_expansion=normal_expansion)
    return model, pair, joint


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("fixed", ["negative", "positive"])
def test_matching_trace_stiffness_and_force_balance(d, fixed):
    m, pair, joint = _case(d, fixed=fixed)
    free = "negative" if fixed == "positive" else "positive"
    force = np.array([.7, -.3, 2.])[:d]
    F = joint.traction_load(force, side=free)
    step = m.step(target=pair, K=joint.stiffness, F=F)
    result = step.solve_result()
    u = pair.value.x.array.reshape(-1, 2, d)
    h = np.diag([1./120., 1./13., 1./7.][:d])
    expected = joint.frame @ h @ joint.frame.T @ force
    free_id = int(free == "positive")
    assert joint.components(free) == tuple(range(d*free_id, d*(free_id+1)))
    with pytest.raises(ValueError, match="side"):
        joint.components("both")
    np.testing.assert_allclose(u[:, free_id], np.broadcast_to(expected, (len(u), d)), atol=1.e-12)
    np.testing.assert_allclose(u[:, 1-free_id], 0., atol=1.e-12)
    # A combined force balance alone cannot identify which trace was loaded.
    loads = np.zeros((2, d))
    loads[free_id] = 2.*force
    # A uniform load on this affine segment or rectangle divides equally.
    nodal = results.nodal_loads(F)
    np.testing.assert_allclose(nodal, np.tile(loads.ravel()/len(u), (len(u), 1)), atol=1.e-12)
    applied = results.external_force_resultant(step.problem).reshape(2, d)
    reactions = results.reaction_resultant(step.problem).reshape(2, d)
    np.testing.assert_allclose(applied, loads, atol=1.e-12)
    np.testing.assert_allclose(reactions, -loads[::-1], atol=1.e-12)
    np.testing.assert_allclose(result.quantity("reaction_force_resultant"), -2.*force, atol=1.e-12)
    np.testing.assert_allclose(result.quantity("relative_force_balance_error"), 0., atol=1.e-12)
    # Add the same translation to both traces. The interface must store exactly
    # the same energy; testing one fixed side alone cannot detect a missing off-diagonal.
    before = operators.quadratic_form(joint.stiffness, pair.value)
    u[:] += np.arange(d) + 1.
    assert operators.quadratic_form(joint.stiffness, pair.value) == pytest.approx(before, rel=1.e-10)


@pytest.mark.parametrize("d", [2, 3])
def test_joint_thermal_free_opening(d):
    m, pair, joint = _case(d)
    temperature = fields.temperature(m.domain)
    temperature.value.interpolate(lambda x: 10. + 2.*x[0])
    step = m.step(target=pair, K=joint.stiffness, F=joint.thermal_load(temperature))
    result = step.solve_result()
    x = pair.space.tabulate_dof_coordinates()[:, 0]
    u = pair.value.x.array.reshape(-1, 2*d)
    np.testing.assert_allclose(u[:, -1], .1*(10.+2.*x), rtol=1.e-12)
    np.testing.assert_allclose(u[:, :-1], 0., atol=1.e-12)
    np.testing.assert_allclose(result.quantity("reaction_force_resultant"), 0., atol=1.e-10)
    np.testing.assert_allclose(result.quantity("external_force_resultant"), 0., atol=1.e-10)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("zero", ["traction", "symbolic_traction", "temperature",
                                  "symbolic_temperature", "expansion"])
def test_joint_zero_load_keeps_both_traces(d, zero):
    m, pair, joint = _case(d, normal_expansion=0. if zero == "expansion" else .1)
    if zero == "traction":
        load = joint.traction_load(np.zeros(d), side="positive")
    elif zero == "symbolic_traction":
        load = joint.traction_load(0.*joint.trace("negative"), side="negative")
    else:
        dt = 0.
        if zero == "symbolic_temperature":
            dt = 0.*fields.temperature(m.domain).value
        elif zero == "expansion":
            dt = fields.temperature(m.domain)
            dt.value.interpolate(lambda x: 10. + x[0])
        load = joint.thermal_load(dt)
        assert ufl.domain.extract_unique_domain(joint.thermal_traction(dt)) == m.domain.ufl_domain()
    test, = load.expression.arguments()
    assert test.ufl_function_space() == pair.space
    np.testing.assert_array_equal(results.nodal_loads(load), np.zeros((2**(d-1), 2*d)))
    step = m.step(target=pair, K=joint.stiffness, F=load)
    step.solve_result()
    np.testing.assert_array_equal(results.external_force_resultant(step.problem), np.zeros(2*d))
    np.testing.assert_array_equal(pair.value.x.array, 0.)


@pytest.mark.parametrize("d", [2, 3])
def test_joint_normal_must_match_geometry_but_sign_follows_side_order(d):
    m, pair, joint = _case(d, fixed="positive")
    with pytest.raises(ValueError, match="perpendicular"):
        operators.elastic_joint(pair, joint.law, normal=np.eye(d)[0], tangent=np.eye(d)[1])
    reverse = operators.elastic_joint(pair, joint.law, normal=-np.eye(d)[-1],
                                     tangent=np.eye(d)[0], normal_expansion=.1)
    m.step(target=pair, K=reverse.stiffness, F=reverse.thermal_load(5.)).solve_result()
    expected = np.zeros(2*d)
    expected[d-1] = .5
    u = pair.value.x.array.reshape(-1, 2*d)
    np.testing.assert_allclose(u, np.broadcast_to(expected, u.shape), atol=1.e-12)


def test_joint_normal_checks_only_selected_cells_and_all_geometry_nodes():
    g = mesh.from_arrays(cells=np.array([[1, 0], [1, 2]]), cell_type="interval",
                         coordinates=np.array([[0., 0.], [1., 1.], [2., 1.]]), comm=MPI.COMM_SELF)
    pair = fields.vector_unknown(g, dim=4)
    law = interfaces.elastic_cohesive(normal_stiffness=2., tangential_stiffness=1.)
    incline = mesh.cells(g, name="incline", where=lambda x: x[0] <= 1.)
    operators.elastic_joint(pair, law, normal=(1., -1.), measure=incline.measure)
    with pytest.raises(ValueError, match="perpendicular"):
        operators.elastic_joint(pair, law, normal=(1., -1.))
    warped = mesh.mapped_grid(axes=([0., 1.], [0., 1.]), cell_type="quadrilateral",
                              mapping=lambda x: np.vstack((x, .2*x[0]*x[1])), comm=MPI.COMM_SELF)
    with pytest.raises(ValueError, match="perpendicular"):
        operators.elastic_joint(fields.vector_unknown(warped, dim=6), law, normal=(0., 0., 1.))


def test_joint_frame_validation():
    m, pair, joint = _case(3)
    with pytest.raises(ValueError, match="explicit first tangent"):
        operators.elastic_joint(pair, joint.law, normal=[0., 0., 1.])
    with pytest.raises(ValueError, match="perpendicular"):
        operators.elastic_joint(pair, joint.law, normal=[0., 0., 1.], tangent=[1., 0., .5])
    with pytest.raises(ValueError, match="2\\*d"):
        operators.elastic_joint(fields.displacement(m.domain), joint.law, normal=[0., 0., 1.])
    with pytest.raises(ValueError, match="scalar"):
        joint.thermal_load(pair)
    with pytest.raises(ValueError, match="finite"):
        joint.thermal_load(np.nan)
    with pytest.raises(ValueError, match="AFM-LOAD-DOMAIN"):
        joint.thermal_load(fields.temperature(_case(3)[0].domain))
    with pytest.raises(ValueError, match="component"):
        joint.traction_load(ufl.zero((2,)), side="positive")
    with pytest.raises(ValueError, match="side"):
        joint.traction_load([1., 0., 0.], side="unknown")
