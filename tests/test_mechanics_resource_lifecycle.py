# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Backend exceptions release owned objects across existing procedures."""
from pathlib import Path
import runpy

import numpy as np
import pytest


def assert_same_state(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same_state(actual[key], expected[key])
    else:
        np.testing.assert_array_equal(actual, expected)


def make_step(kind):
    from agentfem import mechanics, solvers, steps
    tests = Path(__file__).resolve().parents[1]/"tests"
    if kind == "plasticity":
        helpers = runpy.run_path(str(tests/"test_parallel_inelastic.py"))
        model, u = helpers["_model_with_regions"](creep=False)
        return helpers["_distributed_step"](model, u, creep=False)
    if kind == "small_strain_material":
        helpers = runpy.run_path(str(tests/"test_small_strain_material_step.py"))
        model, u, material = helpers["_problem"]()
        return mechanics.small_strain_material_step(displacement=u, material=material,
            external_force=None, constraints=model.constraints, study=model.study,
            incrementation=steps.fixed(2), progress=False,
            solver_options=solvers.newton(maximum_iterations=8, line_search="basic"))
    if kind == "finite_strain_material":
        return runpy.run_path(str(tests/"test_finite_strain_material_step.py"))["build"](degree=2)[0]
    # One axial cell with nu=0 is already equilibrated after Dirichlet
    # projection. An interior plane makes the linear solve necessary.
    return runpy.run_path(str(tests/"test_viscoelasticity.py"))["_global_viscoelastic_relaxation_patch"](nx=2)


@pytest.mark.parametrize("kind", ["plasticity", "small_strain_material", "viscoelasticity", "finite_strain_material"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("phase", ["linear_solve", "residual_lifting"])
def test_owned_backend_objects_are_released(kind, failure, phase, monkeypatch):
    from dolfinx.fem import petsc
    from agentfem import solvers
    step = make_step(kind)
    before = step.solution.x.array.copy()
    state_before = step.state.snapshot()
    response_fields = (step._response_fields() if kind == "small_strain_material" else
                       {name:getattr(step.state, name) for name in ("stress", "tangent")
                        if hasattr(step.state, name)})
    response_before = {name:field.values.copy() for name,field in response_fields.items()}
    captured = []
    def interrupt(*args, **kwargs):
        # The Newton driver owns the RHS as well as the tangent and correction.
        captured.extend(args[:3] if phase == "linear_solve" else args[:1])
        raise failure("injected owned-resource interruption")
    # All four materials use the same solver and assembly boundaries.
    owner, name = ((solvers, "solve_matrix_system") if phase == "linear_solve"
                   else (petsc, "apply_lifting"))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, interrupt)
            # User-material procedures may convert RuntimeError to their
            # documented rejected-increment result; cancellation stays typed.
            with pytest.raises(failure):
                step.solve()
        np.testing.assert_array_equal(step.solution.x.array, before)
        assert_same_state(step.state.snapshot(), state_before)
        for name, value in response_before.items():
            np.testing.assert_array_equal(response_fields[name].values, value)
        assert captured and all(item.handle == 0 for item in captured)
    finally:
        # The baseline defect is recorded without leaking its test resources.
        for item in captured:
            if item.handle:
                item.destroy()
    step.solve()


@pytest.mark.parametrize("event_kind", ["iteration", "increment_converged", "step_completed"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_j2_callback_keeps_accepted_history_and_resumes(event_kind, failure):
    step = make_step("plasticity")
    def reporter(event):
        if event.kind == event_kind and (event.increment or 2) >= 2:
            raise failure("injected later callback")
    step.progress = reporter
    with pytest.raises(failure):
        step.solve()
    expected_factor = .5 if event_kind == "iteration" else 1.
    assert step.accepted_load_factor == expected_factor
    assert len(step.accepted_increments) == int(2*expected_factor)
    assert len(step.energy_history) == len(step.accepted_increments)
    reference = make_step("plasticity")
    reference.solve(until=expected_factor)
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=1.e-12, atol=1.e-14)
    for name, value in reference.state.snapshot().items():
        np.testing.assert_allclose(step.state.snapshot()[name], value, rtol=1.e-12, atol=1.e-14)
    step.progress = False
    if expected_factor != 1.:
        step.solve()
        reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=1.e-12, atol=1.e-14)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_j2_late_energy_failure_restores_the_accepted_boundary(failure, monkeypatch):
    step = make_step("plasticity")
    step.solve(until=.5)
    before = step.solution.x.array.copy()
    state = step.state.snapshot()
    energy = list(step.energy_history)
    original = step._record_energy
    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise failure("late publication failure")
    with monkeypatch.context() as patch:
        patch.setattr(step, "_record_energy", interrupt)
        with pytest.raises(failure):
            step.solve()
    np.testing.assert_array_equal(step.solution.x.array, before)
    for key, value in state.items():
        np.testing.assert_array_equal(step.state.snapshot()[key], value)
    assert step.accepted_load_factor == .5
    assert len(step.accepted_increments) == 1
    assert step.energy_history == energy
    step.solve()
    reference = make_step("plasticity")
    reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=1.e-12, atol=1.e-14)
    for name, value in reference.state.snapshot().items():
        np.testing.assert_allclose(step.state.snapshot()[name], value, rtol=1.e-12, atol=1.e-14)


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("adaptive", [False, True])
def test_viscoelastic_late_energy_failure_restores_boundary(failure, adaptive, monkeypatch):
    from agentfem import steps
    helpers = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_viscoelasticity.py"))
    options = ({"steps":None, "incrementation":steps.automatic(initial=.5, maximum=.5)}
               if adaptive else {})
    step = helpers["_global_viscoelastic_relaxation_patch"](step_options=options)
    step.solve(until=1.)
    before = step._snapshot_accepted_boundary()
    original = step._record_energy
    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise failure("late viscoelastic publication failure")
    with monkeypatch.context() as patch:
        patch.setattr(step, "_record_energy", interrupt)
        with pytest.raises(failure):
            step.solve()
    assert_same_state(step.state.snapshot(), before["state"])
    np.testing.assert_array_equal(step.solution.x.array, before["solution"])
    assert step.accepted_time == 1.
    assert step.energy_history == before["energy_history"]
    assert step.accepted_increments == before["accepted_increments"]
    step.solve()
    reference = helpers["_global_viscoelastic_relaxation_patch"](step_options=options)
    reference.solve(until=1.)
    reference.solve()
    np.testing.assert_allclose(step.solution.x.array, reference.solution.x.array, rtol=1.e-12, atol=1.e-14)
    assert_same_state(step.state.snapshot(), reference.state.snapshot())


@pytest.mark.parametrize("failure", [KeyboardInterrupt, SystemExit])
def test_rate_independent_user_material_cancel_restores_trial(failure):
    step = make_step("small_strain_material")
    before = step.solution.x.array.copy()
    state = step.state.snapshot()
    response = step._response_snapshot()
    def reporter(event):
        if event.kind == "iteration":
            raise failure("cancel rate-independent material")
    step.progress = reporter
    with pytest.raises(failure):
        step.solve()
    np.testing.assert_array_equal(step.solution.x.array, before)
    assert_same_state(step.state.snapshot(), state)
    assert_same_state(step._response_snapshot()[0], response[0])
    assert step.accepted_load_factor == 0.
    step.progress = False
    step.solve()
