# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Matching traces, conjugate loads and rigid translation invariance."""

import numpy as np
import pytest
import ufl
from basix.ufl import element
from mpi4py import MPI

from agentfem import fields, interfaces, mesh, models, operators, studies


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
    np.testing.assert_allclose(u[:, free_id], np.broadcast_to(expected, (len(u), d)), atol=1.e-12)
    np.testing.assert_allclose(u[:, 1-free_id], 0., atol=1.e-12)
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
    with pytest.raises(ValueError, match="side"):
        joint.traction_load([1., 0., 0.], side="unknown")
