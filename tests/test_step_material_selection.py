# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""A model-assembled Step must check, use and report the same material."""

from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, materials, mesh, models, operators, studies
from agentfem.step_providers import (
    StepCapabilityError, StepProvider, StepProviderRegistry, StepRequest,
)


_ROUTES = ("static", "heat", "modal", "explicit", "newmark", "generalized_alpha")


def _case(route):
    domain = mesh.rectangle(
        (0., 0.), (1., 1.), (2, 1), cell_type="quadrilateral", comm=MPI.COMM_SELF,
    )
    solid = {"dimension": 2, "assumption": "plane_strain"}
    options = {}
    if route == "heat":
        study = studies.steady_heat_transfer(dimension=2)
    elif route == "static":
        study = studies.static_solid(**solid)
    elif route == "modal":
        study = studies.modal_solid(**solid)
        options = {"modes": 1}
    else:
        study = studies.dynamic_solid(method=route, **solid)
        options = {"dt": 1.e-4, "steps": 2}
    model = models.create(study=study, mesh=domain)
    field = fields.temperature if route == "heat" else fields.displacement
    return model, model.field(field(domain)), options


def _definition(scale=1.):
    return materials.define(
        "specimen",
        mechanical=constitutive.isotropic_elastic(young=100. * scale, poisson=0., density=1.),
        thermal=SimpleNamespace(conductivity=2. * scale),
    )


def _reject(model, target, options, material, reason):
    selected = dict(options, material=material)
    report = models.step_capability(model, target=target, options=selected)
    assert not report["supported"] and not report["ready"]
    assert any(reason in item["message"] for item in report["rejection_reasons"])
    with pytest.raises(StepCapabilityError, match=reason) as caught:
        model.step(target=target, **selected)
    assert caught.value.details()["rejection_reasons"] == report["rejection_reasons"]
    assert not model.steps


@pytest.mark.parametrize("route", _ROUTES)
def test_material_selection_confirms_the_registered_behavior(route):
    model, target, options = _case(route)
    definition = _definition()
    behavior = model.material(definition)
    other = _definition(3.).resolve_for(model.study)
    if route in {"newmark", "generalized_alpha"}:
        model.body_force((1., 0.), target=target)
    _reject(model, target, options, other, "cannot override")
    _reject(model, target, options, _definition(), "cannot override")
    default = models.step_capability(model, target=target, options=options)
    assert default["ready"]
    for selected in (behavior, definition):
        report = models.step_capability(
            model, target=target, options=dict(options, material=selected),
        )
        assert report["ready"]
        assert report["physical_semantics"] == default["physical_semantics"]
    step = model.step(target=target, material=definition, **options)
    assert step.execution_context.material is behavior


def test_explicit_behavior_matches_uniaxial_plane_strain_response():
    model, u, _ = _case("static")
    behavior = model.material(_definition())
    left = mesh.boundary(model.domain, lambda x: np.isclose(x[0], 0.), name="left", tag=1)
    right = mesh.boundary(model.domain, lambda x: np.isclose(x[0], 1.), name="right", tag=2)
    model.clamp(u, on=left)
    model.traction((1., 0.), on=right)
    step = model.step(target=u, material=behavior)
    step.solve()
    # With nu=0 the exact axial strain is applied traction / Young's modulus.
    x = u.space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(u.value.x.array[0::2], x / 100., atol=1.e-12)
    np.testing.assert_allclose(u.value.x.array[1::2], 0., atol=1.e-12)


def test_multi_region_step_uses_both_thermal_resistances():
    model, temperature, options = _case("heat")
    regions = mesh.partition_cells(
        model.domain, left=lambda x: x[0] < .5, right=lambda x: x[0] >= .5,
    )
    first = model.material(_definition(), region=regions["left"])
    model.material(_definition(3.), region=regions["right"])
    _reject(model, temperature, options, first, "complete registered partition")
    for tag, (position, value) in enumerate(((0., 300.), (1., 380.)), 1):
        face = mesh.boundary(
            model.domain, lambda x, pos=position: np.isclose(x[0], pos), name=f"end_{tag}", tag=tag,
        )
        model.prescribed_temperature(temperature, value, on=face)
    assert models.step_capability(model, target=temperature)["ready"]
    model.step(target=temperature).solve()
    # Equal lengths, conductivities 2 and 6: the first layer takes 3/4 of the rise.
    x = temperature.space.tabulate_dof_coordinates()[:, 0]
    expected = np.interp(x, [0., .5, 1.], [300., 360., 380.])
    np.testing.assert_allclose(temperature.value.x.array, expected, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("route", ("static", "heat", "modal", "newmark"))
def test_complete_operators_require_no_material_registration(route):
    model, target, options = _case(route)
    law = _definition().resolve_for(model.study)
    _reject(model, target, options, law, "Register it")
    if route == "heat":
        options.update(K=model.conduction(target, law), F=operators.heat_source_vector(1., target))
    else:
        options.update(K=model.stiffness(target, law))
        if route != "modal":
            model.body_force((1., 0.), target=target)
            options.update(F=model.external_force(target))
        if route != "static":
            options.update(M=model.mass(target, law))
    _reject(model, target, options, law, "complete operator system")
    assert models.step_capability(model, target=target, options=options)["ready"]
    step = model.step(target=target, **options)
    assert not model.materials and step.execution_context.material is None


def test_custom_provider_retains_its_own_material_semantics():
    model, target, _ = _case("static")
    definition = _definition()
    model.material(definition)
    registry = StepProviderRegistry()
    registry.register(StepProvider(
        name="custom", analyses=("linear_static",), accepts=lambda model, request: True,
        lower=lambda model, request: SimpleNamespace(),
    ))
    request = StepRequest("linear_static", target, {"material": definition})
    assert registry.lower(model, request).execution_context.material is definition
