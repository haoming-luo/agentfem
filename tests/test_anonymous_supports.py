# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Component aliases must identify the same DOFs when allocating reaction names."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, constitutive, constraints, fields, mesh, models, operators, steps, studies


def bottom(x):
    return np.isclose(x[1], 0.0)


def top(x):
    return np.isclose(x[1], 1.0)


def _membrane(method="fix"):
    domain = mesh.rectangular_surface((0., 0., 0.), (2., 1., 0.), (2, 2), comm=MPI.COMM_SELF)
    model = models.create(
        study=studies.static_solid(dimension=3, assumption="shell", nonlinear=True), mesh=domain
    )
    model.material(constitutive.J2LinearIsotropicHardening(
        young=1200., poisson=0., yield_stress=12., hardening_modulus=0.
    ))
    shell = operators.plastic_shell(model, thickness=.2, layers=3, interpolation="DKT")
    impose = getattr(model, method)
    lower = impose(shell.displacement, location=bottom, component=1, value=0.)
    upper = impose(shell.displacement, location=top, component="y", value=.002)
    model.fix(shell.displacement, location=bottom, components=("x", "z"), name="guide")
    model.fix(shell.rotation, location=bottom, components=(0, 1), name="clamp")
    return model, shell, lower, upper


def _step(model, shell):
    return model.step(target=shell, amplitude=amplitudes.ramp(), duration=1.,
                      incrementation=steps.fixed(2))


@pytest.mark.parametrize("method, prefix", [("fix", "fixed_location"), ("prescribe", "prescribed")])
def test_dkt_anonymous_supports_recover_equal_and_opposite_reactions(method, prefix):
    model, shell, lower, upper = _membrane(method)
    step = _step(model, shell)
    result = step.solve_result()

    # Uniaxial membrane: E * width * thickness * extension / length.
    force = 1200. * 2. * .2 * .002 / 1.
    assert step.reaction(lower) == pytest.approx(-force, abs=1e-11)
    assert step.reaction(upper) == pytest.approx(force, abs=1e-11)
    assert abs(step.reaction(lower) + step.reaction(upper)) < 1e-11
    for name, sign in [(prefix, -1), (prefix + "_2", 1)]:
        np.testing.assert_allclose(
            result.histories[f"reaction_{name}_component_1"].values,
            sign * force * np.array([.5, 1.]), atol=1e-11, rtol=0.
        )


def test_dkt_reaction_requires_this_steps_support_not_a_matching_label():
    model, shell, lower, _ = _membrane()
    _, _, foreign, _ = _membrane()
    step = _step(model, shell)
    step.solve()
    assert step.reaction(lower) == pytest.approx(-.96)
    with pytest.raises(ValueError, match="active component"):
        step.reaction(foreign)


@pytest.mark.parametrize("location", [bottom, lambda x: bottom(x) & (x[0] <= 1.)])
def test_dkt_rejects_shared_reaction_dofs_even_when_values_agree(location):
    model, shell, _, _ = _membrane()
    model.fix(shell.displacement, location=location, component="y", name="other")
    with pytest.raises(ValueError, match="overlap"):
        _step(model, shell).solve()
    assert shell.accepted_increment == 0


@pytest.mark.parametrize("dynamic", [False, True])
def test_reserve_component_names_together_and_preserve_explicit_labels(dynamic):
    domain = mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=MPI.COMM_SELF)
    model = models.create(study=studies.static_solid(dimension=2, assumption="plane_stress"),
                          mesh=domain)
    u = fields.displacement(domain)
    prefix = "time_dependent_fixed_location" if dynamic else "fixed_location"
    value = amplitudes.ramp() if dynamic else 0.
    model.fix(u, on=bottom, component="y", value=value)
    model.fix(u, on=bottom, component=0, value=value, name=prefix + "_2")
    pair = model.fix(u, on=top, components=iter([" Y ", 0]), value=value)
    assert [item.name for item in constraints.dirichlet_constraints(model.constraints)] == [
        prefix + "_component_1", prefix + "_2_component_0",
        prefix + "_3_component_1", prefix + "_3_component_0",
    ]
    if dynamic:
        assert [c.update(.25) for c in pair.dirichlet] == [.25, .25]
    with pytest.raises(ValueError, match="duplicates"):
        model.fix(u, on=top, components=("y", 1), value=value)
    assert len(model.constraints) == 3


def test_default_temperature_labels_keep_explicit_names_reserved():
    domain = mesh.rectangle((0., 0.), (1., 1.), (2, 2), comm=MPI.COMM_SELF)
    model = models.create(study=studies.steady_heat_transfer(dimension=2), mesh=domain)
    temperature = model.field(fields.temperature(domain))
    model.prescribed_temperature(temperature, 300., on=bottom, name="prescribed_temperature")
    model.prescribed_temperature(temperature, 350., on=top)
    assert [item.name for item in constraints.dirichlet_constraints(model.constraints)] == [
        "prescribed_temperature", "prescribed_temperature_2",
    ]
