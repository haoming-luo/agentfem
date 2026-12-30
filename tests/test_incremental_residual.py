# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""A driven spring patch, with no fracture law or special-purpose material."""

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import (
    amplitudes,
    constraints,
    fields,
    mesh,
    models,
    operators,
    results,
    studies,
)
from agentfem.results.execution import add_execution_trace


class Spring:
    def __init__(self):
        self.count = 0
        self.past = []

    def internal(self, before, after):
        self.past.append(before.copy())
        self.trial = self.count + 1
        return 2 * after

    def commit(self):
        self.count = self.trial
        self.trial = None

    def rollback(self):
        self.trial = None


class Support:
    fail = False

    def add_to_vector(self, force, u):
        if self.fail:
            raise RuntimeError("rejected force")
        force += u
        return 2 * u


def oscillator(*, load=1.0, support=None, drive=False):
    grid = mesh.rectangle(
        (0.0, 0.0), (1.0, 1.0), (1, 1), cell_type="triangle", comm=MPI.COMM_SELF
    )
    model = models.create(
        study=studies.dynamic_solid(
            dimension=2, assumption="plane_stress", method="explicit"
        ),
        mesh=grid,
    )
    u = model.field(fields.displacement(grid))
    if drive:
        model.constraint(
            constraints.time_dependent_component_dirichlet(
                u,
                0,
                on=mesh.boundary(grid, lambda p: np.isclose(p[0], 1.0)),
                amplitude=amplitudes.Amplitude(
                    "travel", lambda t: t * t, derivatives=(lambda t: 2 * t,)
                ),
                explicit_rates="velocity_control",
            )
        )
    mass = np.ones_like(u.value.x.array)
    force = operators.IncrementalResidual(
        u,
        internal=Spring(),
        boundaries=(support or Support(),),
        external=lambda t: load * mass,
    )
    return model.step(
        target=u,
        dt=0.1,
        steps=5,
        residual=force,
        mass=mass,
        progress=False,
        save_every=4,
    )


def test_accepted_event_output_and_resume_guard(tmp_path):
    step = oscillator()
    seen = []

    def event(info):
        seen.append(step.residual.internal.count)
        return info.index == 3

    step.run(stop_when=event, output=tmp_path / "result.xdmf")
    assert seen == [1, 2, 3]
    assert step.completed_steps == 3 and step.steps == 5 and step.stopped_by_event
    np.testing.assert_allclose(step.last_output_frame_times, [0, 0.3])
    result = step.solve_result()
    assert step.completed_steps == 3
    np.testing.assert_array_equal(
        result.histories["accepted_increment"].values, [1, 2, 3]
    )
    # zero initial acceleration; after first accepted force a1=1.
    np.testing.assert_allclose(step.residual.internal.past[2], 0.01)
    np.testing.assert_allclose(step.state.u.x.array, 0.0297)
    np.testing.assert_allclose(step.residual.boundary_values[0], 0.0594)
    with pytest.raises(RuntimeError, match="terminal event"):
        step.run()
    with pytest.raises(ValueError, match="internal state"):
        step.save_checkpoint(tmp_path / "bad")


def test_boundary_rejection_rolls_back_and_retries():
    face = Support()
    step = oscillator(load=-2.0, support=face)
    step.run(until_step=2)
    before = step.state.u.x.array.copy()
    values = step.residual.boundary_values[0].copy()
    face.fail = True
    with pytest.raises(RuntimeError, match="rejected force"):
        step.run()
    assert step.completed_steps == step.residual.internal.count == 2
    assert step.residual.internal.trial is None
    np.testing.assert_array_equal(step.state.u.x.array, before)
    np.testing.assert_array_equal(step.residual.boundary_values[0], values)
    face.fail = False
    step.run()
    reference = oscillator()
    reference.run()
    np.testing.assert_allclose(step.state.u.x.array, -2 * reference.state.u.x.array)


def test_prescribed_velocity_is_distinct_from_physical_acceleration():
    step = oscillator(drive=True, load=0.0)
    step.run(stop_when=lambda info: info.index == 2)
    driven = step.state.u.x.array > 0
    assert driven.sum() == 2
    np.testing.assert_allclose(step.state.u.x.array[driven], 0.04)
    np.testing.assert_allclose(step.state.v.x.array[driven], 0.4)
    np.testing.assert_allclose(step.state.a.x.array[driven], 0.0)
    with pytest.raises(ValueError, match="declared displacement derivative"):
        constraints.TimeDependentDirichlet(
            None,
            None,
            amplitudes.Amplitude("u", lambda t: t),
            explicit_rates="velocity_control",
        )


def test_bounded_progress_cannot_truncate_scientific_time_history():
    result = results.SimulationResult("clock")
    clock = np.arange(1, 5001) * 0.002
    trace = [
        {"kind": "time_increment", "increment": i, "time": clock[i - 1]}
        for i in (1, 2, 5000)
    ]
    add_execution_trace(result, trace, accepted_times=clock)
    np.testing.assert_allclose(result.histories["time_increment"].values, 0.002)
    np.testing.assert_array_equal(
        result.histories["accepted_increment"].values, np.arange(1, 5001)
    )
    assert result.metadata["execution"]["retained_time_events"] == 3
    with pytest.raises(ValueError, match="strictly increasing"):
        add_execution_trace(
            results.SimulationResult("invalid"), [], accepted_times=[0.1, 0.1]
        )


def test_wrong_physical_study_is_rejected_before_assembly():
    from types import SimpleNamespace

    step = oscillator()
    step.residual.internal.required_assumption = "plane_stress"
    model = SimpleNamespace(study=SimpleNamespace(assumption="plane_strain"))
    with pytest.raises(ValueError, match="plane_stress"):
        step.residual.validate_binding(step.state, model, None)
    assert step.residual.internal.count == 0


def test_managed_display_with_independent_observer_and_sparse_history(tmp_path):
    step = oscillator()
    step.history_every = step.save_every = 2
    observed, saved, extra = [], [], []

    def measure(s, t):
        observed.append(s.completed_steps)
        return {"clock": t}

    def fields_at(info):
        saved.append(info.index)
        return ((step.state.u.value, "m"), (step.state.v.value, "m/s"))

    series = results.UnifiedXDMFTimeSeries(tmp_path / "frames.xdmf", deformation_scale=1.)
    result = step.solve_result(
        output=series.frames(fields_at), on_frame=lambda info: extra.append(info.index),
        history=results.history_group(measure, units={"clock": "s"}),
        stop_when=lambda info: info.index == 3,
    )
    assert observed == [0, 1, 2, 3]
    assert saved == extra == [0, 2, 3]
    assert result.fields["U"].unit == result.fields["UMAG"].unit == "m"
    assert result.fields[step.state.v.value.name].unit == "m/s"
    assert {"fields_xdmf", "fields_hdf5"} <= result.artifacts.keys()
    assert result.metadata["field_output"]["geometry"] == "deformed"
    np.testing.assert_allclose(result.metadata["field_output"]["frame_times"], [0, .2, .3])
    np.testing.assert_allclose(result.histories["clock"].values, [0., .2, .3])


def test_display_rejects_changes_without_publishing_or_replaying(tmp_path):
    step = oscillator()
    series = results.UnifiedXDMFTimeSeries(tmp_path / "frames.xdmf")
    output = series.frames(lambda info: [(step.state.u.value, "m" if not info.index else "mm")])
    with pytest.raises(ValueError, match="without fields"):
        step.solve_result(output=output, fields=(step.state.u,))
    assert not step.completed_steps
    with pytest.raises(ValueError, match="units changed"):
        step.solve_result(output=output)
    assert not series.path.exists()
    assert series.partial_path.exists()
    with pytest.raises(RuntimeError, match="Incomplete observation"):
        step.solve_result()
    with pytest.raises(RuntimeError, match="closed"):
        series.write_fields(0., step.state.u.value)
