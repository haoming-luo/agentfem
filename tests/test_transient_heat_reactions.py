# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Strong reactions include the same weighted capacity used in the solve."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, studies
from agentfem.results.thermal import heat_reaction_history
from agentfem.step_providers import StepCapabilityError


def _annulus():
    g = mesh.rectangle((1., 0.), (2., 1.), (1, 1), cell_type="quadrilateral", comm=MPI.COMM_SELF)
    m = models.create(study=studies.transient_heat_transfer(dimension=2, assumption="axisymmetric"), mesh=g)
    T = m.field(fields.temperature(g, value=300.))
    m.material(constitutive.thermoelastic(
        young=1.e9, poisson=.3, thermal_expansion=0., density=1., specific_heat=2.,
        conductivity=3., reference_temperature=300.))
    return m, T, mesh.face(g, axis=0, value=1.), mesh.face(g, axis=0, value=2.)


def test_inward_boundary_heat_with_generation_storage_and_convection():
    m, T, left, right = _annulus()
    inside = m.prescribed_temperature(T, 301., on=left)
    m.prescribed_temperature(T, 303., on=right)
    m.heat_source(6., target=T)
    m.convection(on=right, coefficient=1., ambient_temperature=310.)
    step = m.step(target=T, dt=.5, steps=2, progress=False)
    from agentfem import results

    result = step.solve_result(history=(heat_reaction_history("inside", on=left),
                                        heat_reaction_history("outside", on=right),
                                        results.heat_reaction_history("support", on=inside)))
    np.testing.assert_array_equal(result.histories["support"].values, result.histories["inside"].values)
    assert step._increment_reaction is None
    # x=r-1. At each radial end use N=1-x or x. Integrate r*[N*(4*dT-6)+6*N']
    # on [0,1], plus -14 at the outer wall. dT=1+2x, then zero.
    np.testing.assert_allclose(result.histories["inside"].values.ravel(),
                               2*np.pi*np.array([0., -25/3, -13.]), atol=1.e-9)
    np.testing.assert_allclose(result.histories["outside"].values.ravel(),
                               2*np.pi*np.array([0., -2., -10.]), atol=1.e-9)


def test_heat_generation_changes_temperature_and_content():
    m, T, _, _ = _annulus()
    m.heat_source(6., target=T)
    result = m.step(target=T, dt=.5, steps=2, progress=False).solve_result()
    np.testing.assert_allclose(T.value.x.array, 303., atol=1.e-10, rtol=0.)
    assert result.histories["applied_heat_rate"].latest == pytest.approx(18*np.pi)


def test_reject_undeclared_radial_weight_in_both_routes():
    m, T, _, _ = _annulus()
    options = dict(dt=.25, steps=1, C=m.heat_capacity(T))
    assert not models.step_capability(m, target=T, options=options)["ready"]
    with pytest.raises(StepCapabilityError, match="radial weight"):
        m.step(target=T, **options)
    with pytest.raises(ValueError, match="2D"):
        studies.transient_heat_transfer(dimension=3, assumption="axisymmetric")


def test_boundary_selector_rejects_ambiguous_reactions_before_solving():
    m, T, left, _ = _annulus()
    m.prescribed_temperature(T, 300., on=left)
    m.prescribed_temperature(T, 300., on=left)
    step = m.step(target=T, dt=.5, steps=1, progress=False)
    with pytest.raises(ValueError, match="unambiguous"):
        step.solve_result(history=[heat_reaction_history("duplicate", on=left)])
    assert step.completed_steps == 0


def test_free_boundary_is_not_a_reaction():
    m, T, left, right = _annulus()
    m.prescribed_temperature(T, 300., on=left)
    step = m.step(target=T, dt=.5, steps=1, progress=False)
    with pytest.raises(ValueError, match="prescribed-temperature boundary"):
        step.solve_result(history=[heat_reaction_history("out", on=right)])
    assert step.completed_steps == 0
