# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Central difference: one complete expert system and one physical inertia."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive, fields, mesh, models, operators, state, studies
from agentfem.step_providers import StepCapabilityError, StepOptionError
from agentfem.validation import ModelValidationError


def _square(method="explicit"):
    domain = mesh.rectangle(
        (0., 0.), (1., 1.), (1, 1), cell_type="quadrilateral", comm=MPI.COMM_SELF,
    )
    study = studies.dynamic_solid(dimension=2, assumption="plane_strain", method=method)
    model = models.create(study=study, mesh=domain)
    return model, model.field(fields.displacement(domain))


def _expert(model, u):
    # Unit square Q1, density 8, body force 24: each of the four nodes
    # has physical mass 2 and horizontal force 6, so acceleration is 3.
    model.body_force((24., 0.), target=u)
    return {
        "mass": np.full_like(u.value.x.array, 0.5),
        "residual": model.force_balance(external=model.external_force(u)),
        "dt": 0.1, "steps": 3, "progress": False,
    }


@pytest.mark.parametrize("entry, mass_kind, preference", [
    ("step", "operator", "explicit"),
    ("step", "inverse", "newmark"),
    ("explicit_dynamics_step", "inverse", "explicit"),
])
def test_expert_mass_and_residual_need_no_registered_material(entry, mass_kind, preference):
    model, u = _square(preference)
    options = _expert(model, u)
    if preference == "newmark":
        options["method"] = "central_difference"
    if mass_kind == "operator":
        options["mass"] = operators.LumpedMassOperator.assemble(u.space, density=8.)
    initial = state.second_order_state(u)
    initial.a.x.array[0::2] = 3.  # supply the consistent nonzero acceleration at t=0
    options["state"] = initial
    report = models.step_capability(model, target=u, options=options)
    assert report["ready"]
    assert report["provider"]["name"] == "central_difference_explicit_dynamics"
    model.check(target=u, step_options=options)
    step = getattr(model, entry)(target=u, **options)
    assert not model.materials and step.residual is options["residual"]
    step.solve()
    t = options["steps"] * options["dt"]
    np.testing.assert_allclose(u.value.x.array[::2], 1.5 * t**2, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(u.value.x.array[1::2], 0., atol=1.e-12)
    np.testing.assert_allclose(step.state.v.x.array[::2], 3. * t, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(step.state.a.x.array[::2], 3., rtol=0., atol=1.e-12)
    for frame in step.history_records:
        assert frame["kinetic_energy"] == pytest.approx(0.5 * 8. * (3. * frame["time"])**2)


@pytest.mark.parametrize("method, missing", [
    ("explicit", "mass"), ("explicit", "residual"),
    ("newmark", None), ("generalized_alpha", None),
])
def test_incomplete_or_implicit_system_still_requires_material(method, missing):
    model, u = _square(method)
    options = _expert(model, u)
    if missing is not None:
        del options[missing]
    assert not models.step_capability(model, target=u, options=options)["supported"]
    with pytest.raises(ModelValidationError) as caught:
        model.check(target=u, step_options=options)
    assert "AFM-MATERIAL-001" in {issue.code for issue in caught.value.report.errors}
    with pytest.raises(StepCapabilityError):
        model.step(target=u, **options)
    assert not model.steps


def _reject_option(model, u, options, key):
    report = models.step_capability(model, target=u, options=options)
    assert not report["supported"] and not report["ready"]
    with pytest.raises(StepOptionError) as caught:
        model.step(target=u, **options)
    assert caught.value.details()["issues"] == report["option_issues"]
    assert report["option_issues"][0]["option"] == key
    assert not model.steps


@pytest.mark.parametrize("law", [constitutive.isotropic_elastic, constitutive.neo_hookean])
def test_automatic_explicit_rejects_unused_global_solve_options(law):
    model, u = _square()
    material = model.material(law(young=1.e3, poisson=0.3, density=8.))
    options = dict(material=material, dt=1.e-4, steps=1, progress=False)
    for key in ("K", "F", "solver_options"):
        _reject_option(model, u, dict(options, **{key: object()}), key)
    if law is constitutive.isotropic_elastic:
        _reject_option(model, u, dict(options, cohesive_force=object()), "cohesive_force")
        _reject_option(model, u, dict(options, mass=np.ones_like(u.value.x.array), dt="auto"), "dt")
        with pytest.raises(ValueError, match="cohesive_force"):
            model.explicit_dynamics_step(target=u, dt=1.e-4, steps=1, cohesive_force=object())
    # A uniform translation has no strain energy. Check both providers and
    # ensure that None defaults forwarded by higher-level APIs remain legal.
    initial = state.second_order_state(u)
    initial.v.x.array[::2] = 2.
    step = model.step(
        target=u, **options, state=initial, mass=np.full_like(u.value.x.array, .5),
        K=None, F=None, solver_options=None, residual=None, cohesive_force=None,
    )
    step.solve()
    np.testing.assert_allclose(u.value.x.array[::2], 2.e-4, rtol=0., atol=1.e-12)
    assert step.history_records[-1]["kinetic_energy"] == pytest.approx(16.)


def test_expert_residual_has_no_automatic_stability_bound():
    model, u = _square()
    options = _expert(model, u)
    options["mass"] = operators.LumpedMassOperator.assemble(u.space, density=8.)
    _reject_option(model, u, dict(options, dt="auto"), "dt")


def test_finite_strain_explicit_cannot_bypass_a_material_partition():
    domain = mesh.rectangle(
        (0., 0.), (1., 1.), (2, 1), cell_type="quadrilateral", comm=MPI.COMM_SELF,
    )
    model = models.create(
        study=studies.dynamic_solid(dimension=2, assumption="plane_strain"), mesh=domain,
    )
    u = model.field(fields.displacement(domain))
    regions = mesh.partition_cells(
        domain, left=lambda x: x[0] < .5, right=lambda x: x[0] >= .5,
    )
    first = model.material(
        constitutive.neo_hookean(young=1.e3, poisson=.3, density=8.), region=regions.left,
    )
    model.material(
        constitutive.neo_hookean(young=2.e3, poisson=.3, density=4.), region=regions.right,
    )
    options = {"dt": 1.e-5, "steps": 1}
    assert models.step_capability(model, target=u, options=options)["ready"]
    options["material"] = first
    assert not models.step_capability(model, target=u, options=options)["supported"]
    with pytest.raises(StepCapabilityError, match="complete registered partition"):
        model.step(target=u, **options)
    assert not model.steps
