# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Thermal conductance, full revolution energy balance and nonlinear steady heat."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import fields, materials, mesh, models, solvers, studies
from agentfem.step_providers import StepCapabilityError


def _wall(k, *, radial=False, nonlinear=False):
    x0 = 1.0 if radial else 0.0
    g = mesh.rectangle(
        (x0, 0.0), (x0 + 1.0, 1.0), (64, 2), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    study = studies.steady_heat_transfer(
        dimension=2, assumption="axisymmetric" if radial else None, nonlinear=nonlinear,
    )
    model = models.create(study=study, mesh=g)
    T = model.field(fields.temperature(g, value=300.0))
    model.material(materials.ThermalConductivity(k))
    model.prescribed_temperature(
        T, 300.0, on=mesh.face(g, axis="x", value=x0 if radial else 1.0)
    )
    return model, T, mesh.face(g, axis="x", value=2.0 if radial else 0.0)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_axisymmetric_weighted_source_flux_and_reaction(nonlinear):
    m, T, outer = _wall(3.0, radial=True, nonlinear=nonlinear)
    m.heat_source(6.0, target=T)
    m.heat_flux(3.0, on=outer)
    step = m.step(target=T)
    step.solve()
    r = T.space.tabulate_dof_coordinates()[:, 0]
    expected = 300.0 + 6.0 * np.log(r) - (r**2 - 1.0) / 2
    np.testing.assert_allclose(T.value.x.array, expected, rtol=0, atol=2.0e-4)
    # Check the 2π factor independently of the temperature distribution.
    assert step.reaction_field().x.array.sum() == pytest.approx(-30.0 * np.pi, rel=1.e-9)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_axisymmetric_convection(nonlinear):
    m, T, outer = _wall(2.0, radial=True, nonlinear=nonlinear)
    m.convection(on=outer, coefficient=1.0, ambient_temperature=310.0)
    m.step(target=T).solve()
    r = T.space.tabulate_dof_coordinates()[:, 0]
    expected = 300.0 + 10.0 * np.log(r) / (1.0 + np.log(2.0))
    np.testing.assert_allclose(T.value.x.array, expected, rtol=0, atol=2.0e-4)


def _table():
    return materials.temperature_property(
        [280.0, 330.0], [1.6, 2.6], extrapolation="constant"
    )


def test_temperature_dependent_steady_wall():
    m, T, _ = _wall(_table(), nonlinear=True)
    m.heat_source(40.0, target=T)
    step = m.step(target=T, solver_options=solvers.newton(
        relative_tolerance=1.e-11, absolute_tolerance=1.e-11,
    ))
    step.solve()
    x = T.space.tabulate_dof_coordinates()[:, 0]
    expected = 300.0 + (np.sqrt(1.0 + 0.2 * (1.0 - x**2)) - 1.0) / .01
    np.testing.assert_allclose(T.value.x.array, expected, rtol=0, atol=1.e-8)
    assert 1 < step.last_solve_info.iterations < 8


def test_no_silent_freeze_or_double_weighting():
    m, T, _ = _wall(_table())
    with pytest.raises(StepCapabilityError, match="nonlinear=True"):
        m.step(target=T)
    m, T, _ = _wall(1.0, radial=True)
    with pytest.raises(StepCapabilityError, match="radial weight"):
        m.step(target=T, K=m.conduction(T))


def test_nonlinear_failure_restores_temperature():
    m, T, _ = _wall(_table(), nonlinear=True)
    m.heat_source(40.0, target=T)
    start = T.value.x.array.copy()
    step = m.step(target=T, solver_options=solvers.newton(maximum_iterations=1))
    with pytest.raises(RuntimeError):
        step.solve_result()
    np.testing.assert_array_equal(T.value.x.array, start)


def test_explicit_conduction_operator_accepts_registered_flux():
    from agentfem import operators

    g = mesh.rectangle((0., 0.), (1., 1.), (4, 2), comm=MPI.COMM_SELF)
    m = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=g)
    T = m.field(fields.temperature(g, value=300.))
    m.prescribed_temperature(T, 300., on=mesh.face(g, axis="x", value=0.))
    m.heat_flux(5., on=mesh.face(g, axis="x", value=1.))
    m.step(target=T, K=operators.conduction_operator(T, 2.)).solve()
    x = T.space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(T.value.x.array, 300. + 2.5 * x, atol=1.e-9, rtol=0)


@pytest.mark.parametrize("k", [0., -1., np.inf, np.nan])
def test_conductivity_must_be_positive(k):
    with pytest.raises(ValueError, match="finite and positive"):
        materials.ThermalConductivity(k)
