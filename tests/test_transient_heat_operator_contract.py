# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Operator overrides must describe one implicit-Euler heat equation."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, materials, mesh, models, operators, procedures, studies
from agentfem.step_providers import StepCapabilityError


def _unit_square(*, nonlinear=False):
    domain = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (1, 1), cell_type="quadrilateral", comm=MPI.COMM_SELF
    )
    model = models.create(study=studies.transient_heat_transfer(dimension=2), mesh=domain)
    temperature = model.field(fields.temperature(domain, value=300.0))
    law = constitutive.thermoelastic
    conductivity = 1.0
    if nonlinear:
        law = constitutive.temperature_dependent_thermoelastic
        conductivity = materials.temperature_property(
            [300.0, 400.0], [1.0, 2.0], extrapolation="constant"
        )
    model.material(law(
        young=1.e9, poisson=0.3, thermal_expansion=1.e-5, density=1.0,
        specific_heat=2.0, conductivity=conductivity, reference_temperature=300.0,
    ))
    return model, temperature


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("explicit_material", [False, True])
def test_heat_request_and_execution_agree_on_enthalpy(nonlinear, explicit_material):
    model, temperature = _unit_square(nonlinear=nonlinear)
    options = dict(dt=.25, steps=2, progress=False)
    if explicit_material:
        options["material"] = model.materials[0].item
    info = models.step_capability(model, target=temperature, options=options)
    assert info["ready"] and info["procedure"]["nonlinear"] is nonlinear
    step = model.step(target=temperature, procedure="backward_euler", **options)
    assert step.procedure.summary() == info["procedure"]
    step.run()
    np.testing.assert_allclose(temperature.value.x.array, 300., atol=1e-10, rtol=0)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_incompatible_explicit_heat_procedure_rejected_before_registration(nonlinear):
    model, temperature = _unit_square(nonlinear=nonlinear)
    request = procedures.implicit_euler(nonlinear=not nonlinear)
    options = dict(dt=.25, steps=1)
    info = models.step_capability(model, target=temperature, procedure=request, options=options)
    assert not info["supported"] and info["procedure"] == request.summary()
    with pytest.raises(StepCapabilityError, match="nonlinear flag"):
        model.step(target=temperature, procedure=request, **options)
    assert not model.steps


@pytest.mark.parametrize("entry", ["step", "heat_transfer_step"])
def test_capacity_override_preserves_insulated_uniform_temperature(entry):
    model, temperature = _unit_square()
    step = getattr(model, entry)(
        target=temperature, dt=0.25, steps=3, progress=False,
        C=2.0 * model.heat_capacity(temperature),
    )
    result = step.solve_result()

    np.testing.assert_allclose(temperature.value.x.array, 300.0, rtol=0, atol=1.e-10)
    assert result.histories["thermal_content"].latest == pytest.approx(4.0 * 300.0)
    assert result.histories["heat_balance_residual"].latest == pytest.approx(0.0, abs=1.e-9)


@pytest.mark.parametrize("source_name", ["Q", "F"])
def test_source_heats_the_overridden_capacity_once_per_increment(source_name):
    model, temperature = _unit_square()
    options = {
        "dt": 0.25, "steps": 3, "progress": False,
        "C": operators.capacity_operator(temperature, 4.0).expression,
        source_name: operators.heat_source_vector(8.0, temperature),
    }
    assert models.step_capability(model, target=temperature, options=options)["ready"]
    result = model.step(target=temperature, **options).solve_result()

    # Insulated unit volume: C_v (T - T_initial) = q t.
    expected = 300.0 + 8.0 * (3 * 0.25) / 4.0
    np.testing.assert_allclose(temperature.value.x.array, expected, rtol=0, atol=1.e-10)
    assert result.histories["applied_heat_rate"].latest == pytest.approx(8.0)
    assert result.histories["heat_balance_residual"].latest == pytest.approx(0.0, abs=1.e-9)


@pytest.mark.parametrize("entry", ["step", "heat_transfer_step"])
def test_conduction_override_controls_decay_of_insulated_q1_mode(entry):
    model, temperature = _unit_square()
    temperature.value.interpolate(lambda x: 300.0 + 6.0 * (x[0] - 0.5))
    temperature.value.x.scatter_forward()
    dt = 1.0 / 24.0
    stiffness = operators.conduction_operator(temperature, 4.0)
    step = getattr(model, entry)(
        target=temperature, dt=dt, steps=2, progress=False,
        K=stiffness if entry == "step" else stiffness.expression,
    )
    step.solve()

    # One Q1 cell: phi=x-1/2 has integral(phi^2)=1/12, integral(|grad phi|^2)=1.
    # Its implicit Euler amplitude decays by 1/(1+12*k*dt/C_v) on each step.
    x = temperature.space.tabulate_dof_coordinates()[:, 0]
    expected = 300.0 + 6.0 * (x - 0.5) / (1.0 + 12.0 * 4.0 * dt / 2.0) ** 2
    np.testing.assert_allclose(temperature.value.x.array, expected, rtol=0, atol=1.e-10)


def test_same_amplitude_drives_conduction_and_heat_source():
    from agentfem import amplitudes

    model, temperature = _unit_square()
    temperature.value.interpolate(lambda x: 300. + 6.*(x[0] - .5))
    dt = 1. / 24.
    source = model.heat_source(8., amplitude=amplitudes.tabular([0., dt, 2.*dt], [1., 1., 2.]))
    stiffness = operators.conduction_operator(temperature, source.scale)
    step = model.step(target=temperature, dt=dt, steps=2, K=stiffness, progress=False)
    step.solve()
    # Mean rises by dt*sum(q_i)/C_v. The linear mode uses k=1 then k=2.
    x = temperature.space.tabulate_dof_coordinates()[:, 0]
    expected = 300. + dt*24./2. + 6.*(x-.5)/((1.+6.*dt)*(1.+12.*dt))
    np.testing.assert_allclose(temperature.value.x.array, expected, rtol=0, atol=1.e-10)
    assert step.operator_lifecycle_summary()["time_inputs"]["changes_operator"]


def _assert_rejected(model, temperature, options, message):
    options = dict(options, dt=0.25, steps=1)
    capability = models.step_capability(model, target=temperature, options=options)
    assert not capability["supported"] and not capability["ready"]
    with pytest.raises(StepCapabilityError, match=message) as caught:
        model.step(target=temperature, **options)
    assert caught.value.details()["rejection_reasons"] == capability["rejection_reasons"]
    assert not model.steps


def test_heat_source_aliases_are_mutually_exclusive():
    model, temperature = _unit_square()
    source = operators.heat_source_vector(8.0, temperature)
    _assert_rejected(model, temperature, {"Q": source, "F": source}, "Q= or F=")


@pytest.mark.parametrize("name", ["C", "K"])
def test_enthalpy_rejects_matrix_overrides_at_discovery_and_both_entries(name):
    model, temperature = _unit_square(nonlinear=True)
    operator = operators.capacity_operator if name == "C" else operators.conduction_operator
    options = {name: operator(temperature, 1.0)}
    message = "Do not also pass C= or K="
    _assert_rejected(model, temperature, options, message)
    with pytest.raises(ValueError, match=message):
        model.heat_transfer_step(target=temperature, dt=0.25, steps=1, **options)
    assert not model.steps
