# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical controls for generalized motion; no external benchmark inputs."""

import numpy as np
import pytest
import ufl
from dolfinx import mesh as dm
from mpi4py import MPI

from agentfem import boundary_models, dynamics, fields, models, operators, studies

METHODS = ("central_difference", "newmark")


@pytest.mark.parametrize("method", METHODS)
def test_segmented_generalized_motion_is_one_absolute_clock(method):
    times = []

    def applied(t):
        times.append(float(t))
        return [3.0, -2.0]

    h = dynamics.generalized_response(
        mass=(2.0, 4.0),
        force=applied,
        initial_position=[1.0, 0.0],
        initial_velocity=[0.0, 1.0],
        dt=0.01,
        steps=(3, 2, 6),
        method=method,
    )
    t = np.arange(12) * 0.01
    assert h.block_ends == (3, 5, 11)
    np.testing.assert_allclose(times, t)
    np.testing.assert_allclose(
        h.displacement, np.c_[1.0 + 0.75 * t * t, t - 0.25 * t * t], atol=1.0e-13
    )
    np.testing.assert_allclose(h.velocity, np.c_[1.5 * t, 1.0 - 0.5 * t], atol=1.0e-13)
    assert h.normal_force.shape == (len(t), 0)


@pytest.mark.parametrize("method", METHODS)
def test_yielding_stop_unloads_without_erasing_its_set(method):
    stop = dynamics.UnilateralStop(normal=(-1.0,), stiffness=100.0, gap=0.1, yield_force=8.0)
    args = dict(
        mass=3.0,
        force=10.0,
        initial_position=-0.20,
        initial_velocity=1.0,
        dt=0.01,
        method=method,
        stops=[stop],
    )
    split = dynamics.generalized_response(**args, steps=(4, 11))
    full = dynamics.generalized_response(**args, steps=15)
    np.testing.assert_array_equal(full.displacement, split.displacement)
    np.testing.assert_allclose(split.permanent_set, 0.02, atol=1.0e-13)
    contact = 100.0 * np.maximum(0.0, -split.displacement - 0.12)
    np.testing.assert_allclose(split.normal_force, contact, atol=1.0e-10)
    np.testing.assert_allclose(3.0 * split.acceleration, 10.0 + contact, atol=1.0e-9)
    assert split.normal_force[-1, 0] == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_friction_on_a_redundant_set_of_contacts(method):
    # Three parallel sliders on two coordinates. Resultants cannot determine
    # the individual forces. Each closed contact must satisfy its own cap.
    law = boundary_models.PenaltyCoulombFrictionLaw(0.25, 100.0)
    stops = [
        dynamics.UnilateralStop(
            normal=[0.0, 1.0],
            stiffness=10.0,
            gap=-g,
            tangent=[1.0, 0.0],
            friction=law,
            tangential_damping=4.0,
        )
        for g in (0.3, 0.6, 0.9)
    ]
    h = dynamics.generalized_response(
        mass=[2.0, 2.0],
        force=[5.0, 18.0],
        dt=0.01,
        steps=(1, 4),
        initial_velocity=[1.0, 0.0],
        stops=stops,
        method=method,
    )
    np.testing.assert_allclose(h.shear_force, 0.25 * h.normal_force, atol=1.0e-10)
    np.testing.assert_allclose(h.normal_force[0], [3.0, 6.0, 9.0])
    np.testing.assert_allclose(h.acceleration[:, 0], 0.25, atol=1.0e-8)
    np.testing.assert_allclose(h.displacement[:, 1], 0.0, atol=1.0e-11)


def test_failure_does_not_commit_or_leak_a_plastic_offset_to_a_new_run():
    stop = dynamics.UnilateralStop(normal=[1.0], stiffness=40.0, yield_force=2.0)
    args = dict(mass=1.0, dt=0.1, steps=3, method="newmark", stops=[stop])
    with pytest.raises(ValueError, match="force"):
        dynamics.generalized_response(**args, force=lambda t: 100.0 if t < 0.25 else np.nan)
    fresh = dynamics.generalized_response(**args, force=0.0)
    np.testing.assert_array_equal(fresh.permanent_set, 0.0)
    np.testing.assert_array_equal(fresh.displacement, 0.0)


@pytest.mark.parametrize("method", METHODS)
def test_motion_away_from_stop_releases_stick_and_dashpot(method):
    law = boundary_models.PenaltyCoulombFrictionLaw(0.9, 25.0)
    stop = dynamics.UnilateralStop(
        normal=(0.0, 1.0),
        gap=-0.01,
        stiffness=100.0,
        tangent=(1.0, 0.0),
        friction=law,
        tangential_damping=0.2,
    )
    h = dynamics.generalized_response(
        method=method,
        dt=0.002,
        steps=8,
        mass=[2.0, 1.0],
        initial_velocity=[0.1, -1.0],
        force=[0.0, 0.0],
        stops=[stop],
    )
    assert h.shear_force[0, 0] == pytest.approx(0.02)
    speed = (
        (h.displacement[1, 0] - h.displacement[0, 0]) / 0.002
        if method == "central_difference"
        else h.velocity[1, 0]
    )
    # Damping is not committed as elastic slip, even on the first increment.
    assert h.shear_force[1, 0] == pytest.approx(25 * h.displacement[1, 0] + 0.2 * speed)
    np.testing.assert_array_equal(h.normal_force[-1], 0.0)
    np.testing.assert_array_equal(h.shear_force[-1], 0.0)


@pytest.mark.parametrize(
    "option",
    [
        {"steps": (3, 0)},
        {"steps": True},
        {"steps": []},
        {"mass": 0.0},
        {"mass": [1.0, np.nan]},
        {"mass": 1j},
        {"force": [2.0, 3.0]},
        {"dt": -1.0},
        {"method": "other"},
        {"dt": True},
        {"mass": True},
        {"dt": [0.01]},
        {"stiffness": np.inf},
        {"initial_velocity": [0.0, 1.0]},
        {"stiffness": 400.0},
        {"solver_options": object()},
        {"stops": [dynamics.UnilateralStop(normal=[1.0, 2.0], stiffness=1.0)]},
    ],
)
def test_inconsistent_inputs_are_rejected(option):
    args = dict(mass=1.0, force=0.0, dt=0.1, steps=2, method="central_difference")
    with pytest.raises(ValueError):
        dynamics.generalized_response(**(args | option))


def test_load_failure_releases_implicit_solver_at_the_accepted_boundary(monkeypatch):
    from agentfem import problems

    factory = problems.implicit_dynamics
    closed = []

    def tracked(**kwargs):
        step = factory(**kwargs)
        close = step.close

        def close_and_record():
            close()
            closed.append(step.completed_steps)

        monkeypatch.setattr(step, "close", close_and_record)
        return step

    monkeypatch.setattr(problems, "implicit_dynamics", tracked)
    with pytest.raises(ValueError, match="force"):
        dynamics.generalized_response(
            mass=2.0,
            stiffness=4.0,
            force=lambda t: 3.0 if t < 0.15 else np.nan,
            dt=0.1,
            steps=(1, 2),
            method="newmark",
        )
    assert closed[-1] == 1


def test_contact_law_rejects_undefined_directions_and_properties():
    for option in (
        dict(normal=0.0),
        dict(tangent=[1.0]),
        dict(stiffness=-1.0),
        dict(yield_force=0.0),
        dict(gap=np.nan),
        dict(tangential_damping=1.0),
        dict(stiffness=[1.0]),
        dict(normal=(1.0, 2.0), tangent=(1.0,), friction=None),
    ):
        with pytest.raises(ValueError):
            dynamics.UnilateralStop(**(dict(normal=[1.0], stiffness=1.0) | option))


@pytest.mark.parametrize("method,beta", [("newmark", 0.25), ("central_difference", 0.0)])
def test_modal_load_uses_mass_normalization_and_correct_support(method, beta):
    domain = dm.create_interval(MPI.COMM_SELF, 1, [0.0, 2.0])
    model = models.create(study=studies.modal_solid(dimension=1), mesh=domain)
    u = model.field(fields.scalar_unknown(domain, name="u"))
    model.fix(u, location=lambda X: np.isclose(X[0], 0.0))
    K = operators.from_ufl(10.0 * u.trial.dx(0) * u.test.dx(0) * ufl.dx, name="K")
    M = operators.from_ufl(3.0 * u.trial * u.test * ufl.dx, name="M")
    F = operators.from_ufl(3.0 * u.test * ufl.dx, name="F")
    step = model.step(target=u, K=K, M=M, modes=1)
    modal = dynamics.project_modal_load(step, F, frequencies_hz=(0.0, 1.0))
    y = modal.response(amplitude=lambda t: 1.0, dt=0.1, steps=1, method=method)
    # Reduced scalar bar: K=10/L, M=3L/3, free nodal force=3L/2.
    np.testing.assert_allclose(modal.basis.eigenvalues, [2.5])
    np.testing.assert_allclose(
        y[1, np.argsort(u.space.tabulate_dof_coordinates()[:, 0])],
        [0.0, 0.5 * 0.1**2 * 1.5 / (1.0 + beta * 0.1**2 * 2.5)],
        atol=1.0e-13,
    )
    with pytest.raises(ValueError, match="vector load"):
        dynamics.project_modal_load(step, K, frequencies_hz=(0.0, 1.0))
    with pytest.raises(ValueError, match="Interval contains"):
        dynamics.project_modal_load(step, F, frequencies_hz=(0.0, 0.1))
    with pytest.raises(ValueError, match="per mode"):
        dynamics.ModalLoad(modal.basis, [1.0, 1.0])
    with pytest.raises(ValueError, match="finite scalar"):
        modal.response(amplitude=lambda t: np.nan, dt=0.1, steps=1, method=method)
