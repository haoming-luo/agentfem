from __future__ import annotations

import json

import basix.ufl
import numpy as np
import pytest
import ufl
from dolfinx import fem
from mpi4py import MPI

from agentfem import (
    checkpointing,
    constitutive,
    fields,
    mesh,
    models,
    results,
    studies,
    time,
)


def _left(x):
    return np.isclose(x[0], 0.0)


def _right(x):
    return np.isclose(x[0], 1.0)


def _dynamic_step(*, implicit: bool, checkpoint=None, update_load=None, unit_system=None):
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.2),
        (3, 1),
        comm=MPI.COMM_SELF,
        cell_type="triangle",
    )
    model = models.create(
        study=studies.dynamic_solid(
            dimension=2,
            assumption="plane_stress",
            method="newmark" if implicit else "explicit",
        ),
        mesh=domain,
        units=unit_system,
    )
    displacement = model.field(fields.displacement(domain))
    model.material(
        constitutive.isotropic_elastic(
            young=2.0e5,
            poisson=0.3,
            density=1.0e3,
        )
    )
    model.clamp(
        displacement,
        on=mesh.boundary(domain, _left, name="left", tag=1),
    )
    model.traction(
        (10.0, 0.0),
        on=mesh.boundary(domain, _right, name="right", tag=2),
    )
    return model.step(
        target=displacement,
        dt=1.0e-4,
        steps=4,
        progress=False,
        checkpoint=checkpoint,
        update_load=update_load,
    )


@pytest.mark.parametrize("implicit", [False, True])
def test_dynamics_restart_matches_uninterrupted_state_and_energy(tmp_path, implicit):
    reference = _dynamic_step(implicit=implicit)
    reference.run()

    partial = _dynamic_step(implicit=implicit)
    partial.run(until_step=2)
    checkpoint = partial.save_checkpoint(
        tmp_path / ("implicit" if implicit else "explicit")
    )
    serialized = checkpoint.read_text(encoding="utf-8")
    manifest = json.loads(serialized)
    # Machine-facing restart keeps all history, without indentation expansion.
    assert serialized.count("\n") == 1
    assert len(serialized) < len(json.dumps(manifest, indent=2, sort_keys=True))
    assert manifest["completed_steps"] == 2
    assert manifest["portable"] is False
    assert manifest["portability"] == "same mesh partition and MPI size"

    restarted = _dynamic_step(implicit=implicit)
    restarted.load_checkpoint(checkpoint)
    restarted.run()

    assert restarted.completed_steps == reference.completed_steps == 4
    np.testing.assert_allclose(
        restarted.state.u.value.x.array,
        reference.state.u.value.x.array,
    )
    np.testing.assert_allclose(
        restarted.state.v.value.x.array,
        reference.state.v.value.x.array,
    )
    np.testing.assert_allclose(
        restarted.state.a.value.x.array,
        reference.state.a.value.x.array,
    )
    # Records are nested dictionaries: compare exactly, preserving the old
    # nonnumeric fallback rather than passing unsupported nesting to approx.
    assert restarted.history_records == reference.history_records
    simulation = restarted.solve_result()
    assert {
        "kinetic_energy",
        "strain_energy",
        "total_mechanical_energy",
    } <= set(simulation.histories)
    assert next(iter(simulation.checkpoints.values())).portable is False


def _heat_step(*, checkpoint=None, steps: int = 4, unit_system=None):
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 0.2),
        (3, 1),
        comm=MPI.COMM_SELF,
        cell_type="triangle",
    )
    model = models.create(
        study=studies.transient_heat_transfer(dimension=2),
        mesh=domain,
        units=unit_system,
    )
    temperature = model.field(fields.temperature(domain, value=400.0))
    model.material(
        constitutive.thermoelastic(
            young=1.0e9,
            poisson=0.3,
            density=1000.0,
            thermal_expansion=1.0e-5,
            conductivity=10.0,
            specific_heat=500.0,
            reference_temperature=300.0,
        )
    )
    model.convection(
        on=mesh.boundary(domain, _right, name="right", tag=1),
        coefficient=25.0,
        ambient_temperature=300.0,
    )
    return model.step(
        target=temperature,
        dt=0.5,
        steps=steps,
        progress=False,
        checkpoint=checkpoint,
    )


def test_heat_ledger_restores_only_once_after_loading(tmp_path, monkeypatch):
    live = _heat_step()
    monitor = type(live.history_monitor)
    original = monitor.restore
    restored = []

    def record_restore(self, row):
        restored.append(row["time"])
        return original(self, row)

    monkeypatch.setattr(monitor, "restore", record_restore)
    live.run(until_step=2)
    checkpoint = live.save_checkpoint(tmp_path / "paused")
    live.run()
    assert restored == []

    resumed = _heat_step()
    resumed.load_checkpoint(checkpoint)
    resumed.run(until_step=3)
    resumed.run()
    assert restored == [2 * live.dt]
    assert resumed.history_records == live.history_records


@pytest.mark.parametrize('kind', ['explicit', 'implicit', 'heat'])
def test_output_segment_reset_and_declared_units_leave_solution_unchanged(tmp_path, kind):
    from agentfem import units
    def make(unit_system=None):
        if kind == 'heat':
            return _heat_step(unit_system=unit_system)
        return _dynamic_step(implicit=kind=='implicit', unit_system=unit_system)
    reference = make()
    reference.run()
    declared = units.consistent(length='mm',mass='tonne',time='ms')
    full = make(declared)
    written = full.solve_result(output=tmp_path/'full.xdmf')
    step = make(declared)
    step.save_every = 1
    step.run(output=tmp_path/'first.xdmf', until_step=2)
    first_times = step.last_output_frame_times
    assert len(first_times) == 3
    # Finish without output: neither the old path nor its frame count applies.
    last = step.solve_result()
    assert step.last_output is None and step.last_output_frame_times is None
    assert 'field_output' not in last.metadata
    assert len(first_times) == 3
    primary = step.current if kind=='heat' else step.state.u.value
    baseline = reference.current if kind=='heat' else reference.state.u.value
    np.testing.assert_allclose(primary.x.array, baseline.x.array, rtol=1e-12, atol=1e-12)
    assert written.fields[primary.name].unit == ('K' if kind=='heat' else 'mm')
    assert last.fields[primary.name].unit == ('K' if kind=='heat' else 'mm')
    histories = [h for h in last.histories.values() if h.abscissa_name=='time']
    assert histories and all(h.abscissa_unit=='ms' for h in histories)


@pytest.mark.parametrize("implicit", [False, True])
def test_dynamics_checkpoint_policy_writes_accepted_cadence(tmp_path, implicit):
    policy = checkpointing.every(2, directory=tmp_path / "dynamics")
    step = _dynamic_step(implicit=implicit, checkpoint=policy)

    result = step.solve_result()

    assert [item.coordinate_value for item in result.checkpoints.values()] == [
        pytest.approx(2.0e-4),
        pytest.approx(4.0e-4),
    ]
    assert all(item.path.is_file() for item in result.checkpoints.values())


def test_heat_checkpoint_policy_always_records_final_state(tmp_path):
    policy = checkpointing.every(3, directory=tmp_path / "heat")
    step = _heat_step(checkpoint=policy, steps=4)

    step.run()

    assert [item.coordinate_value for item in step.checkpoints] == [
        pytest.approx(1.5),
        pytest.approx(2.0),
    ]
    final = json.loads(step.checkpoints[-1].path.read_text(encoding="utf-8"))
    assert final["completed_steps"] == 4
    assert policy.summary()["retention"] == "all_scheduled_checkpoints"


def test_heat_checkpoint_policy_can_request_portable_state(tmp_path):
    policy = checkpointing.every(
        1,
        directory=tmp_path / "portable-heat",
        portable=True,
    )
    step = _heat_step(checkpoint=policy, steps=1)

    result = step.solve_result()

    record = next(iter(result.checkpoints.values()))
    manifest = json.loads(record.path.read_text(encoding="utf-8"))
    assert record.portable is True
    assert manifest["portable"] is True
    assert (record.path.parent / manifest["portable_state"]["path"]).is_file()
    assert result.metadata["step"]["checkpoint_policy"]["portable"] is True


def test_checkpoint_policy_can_keep_only_latest_published_states(tmp_path):
    directory = tmp_path / "retained"
    policy = checkpointing.every(1, directory=directory, keep_last=2)
    step = _heat_step(checkpoint=policy, steps=4)

    result = step.solve_result()

    assert [item.coordinate_value for item in result.checkpoints.values()] == [
        pytest.approx(1.5),
        pytest.approx(2.0),
    ]
    assert len(tuple(directory.glob("*.checkpoint.json"))) == 2
    assert len(tuple(directory.glob("*.npz"))) == 2
    assert policy.summary()["retention"] == "latest_2_scheduled_checkpoints"
    assert result.metadata["step"]["checkpoint_policy"]["keep_last"] == 2


def test_transient_result_accepts_shared_history_and_probe_requests():
    step = _heat_step()
    requests = (
        results.history(
            "mean_temperature_dof",
            lambda accepted_step, time: np.mean(accepted_step.current.x.array),
            unit="K",
            description="Mean temperature interpolation coefficient.",
        ),
        results.probe_history(
            "center_temperature",
            at=(0.5, 0.1),
            unit="K",
        ),
    )

    simulation = step.solve_result(history=requests)

    assert len(simulation.histories["mean_temperature_dof"].values) == 5
    assert simulation.histories["mean_temperature_dof"].unit == "K"
    assert simulation.histories["center_temperature"].unit == "K"
    assert simulation.metadata["transient"]["history_requests"] == [
        request.summary() for request in requests
    ]
    assert simulation.metadata["step"]["history_requests"] == [
        request.summary() for request in requests
    ]
    assert simulation.performance["scope"] == "transient_run_and_result_call"
    assert simulation.performance["measurement_boundary"]["start"] == (
        "entry to the first recorded transient run call"
    )
    assert {"run_wall", "result_assembly", "total"} <= set(
        simulation.performance["stages"]
    )
    assert np.all(
        np.diff(simulation.histories["center_temperature"].values) <= 0.0
    )


@pytest.mark.parametrize("history_every, stop", [(1, 3), (2, 3), (3, 3), (5, 4)])
def test_group_observes_each_station_once_independent_of_storage(history_every, stop):
    step = _dynamic_step(implicit=False)
    step.history_every = history_every
    visits = []

    def measure(step, time):
        k = step.completed_steps
        visits.append((k, time))
        return {"signal": k, "signed": -k}

    group = results.history_group(measure, units={"signed": "N", "signal": "1"})
    with pytest.raises(RuntimeError, match="No accepted"):
        _ = group.current
    step.run(history=group, stop_when=lambda info: group.current["signal"] == stop)
    history = step.solve_result().histories["signed"]
    np.testing.assert_array_equal(history.values, -np.array(sorted({0, *range(history_every, stop, history_every), stop})))
    assert history.unit == "N"
    assert visits == [(k, k*step.dt) for k in range(stop+1)]
    with pytest.raises(TypeError):
        group.current["signed"] = 23


def test_observation_runs_between_stored_frames_without_stop_rule():
    step = _dynamic_step(implicit=False)
    step.history_every = 3
    calls = []

    def force(s, t):
        calls.append(t)
        return {"force": 10 - s.completed_steps}

    group = results.history_group(force, units={"force": "N"})
    step.run(history=group, until_step=2)
    assert group.current["force"] == 8 and len(step.history_records) == 1
    step.run(history=group)
    assert group.current["force"] == 6
    np.testing.assert_array_equal(calls, np.arange(5)*step.dt)
    np.testing.assert_array_equal(step.solve_result().histories["force"].values, [10, 7, 6])


def test_group_peaks_include_discarded_rows_and_are_scoped_to_one_solve():
    step = _dynamic_step(implicit=False)
    step.history_every = 3
    signal = [-9., -4., -1., -3., -7.]
    group = results.history_group(
        lambda s, t: {"signed": signal[s.completed_steps]}, units={"signed": "N"},
    )
    step.run(history=group)
    stored = step.solve_result().histories["signed"]
    assert list(stored.values) == [-9., -3., -7.]
    assert group.maximum["signed"] == -1.
    with pytest.raises(TypeError):
        group.maximum["signed"] = 0.
    second = _dynamic_step(implicit=False)
    with pytest.raises(ValueError, match="fresh history group"):
        second.run(history=group)
    assert second.completed_steps == 0


@pytest.mark.parametrize("bad", [{"force": float("nan")}, {"other": 0.}])
def test_invalid_group_payload_cannot_hide_between_stored_stations(bad):
    step = _dynamic_step(implicit=False)
    step.history_every = 3
    group = results.history_group(
        lambda s, t: bad if s.completed_steps == 2 else {"force": 2.},
        units={"force": "N"},
    )
    with pytest.raises(ValueError):
        step.run(history=group)
    assert step.completed_steps == 2
    with pytest.raises(RuntimeError, match="No accepted"):
        _ = group.current


@pytest.mark.parametrize("stop", [1, 2, 3, 4])
def test_terminal_frame_is_unique_and_result_does_not_continue(tmp_path, stop):
    step = _dynamic_step(implicit=False)
    step.save_every = 2
    visits = []

    def done(info):
        visits.append(info.index)
        return info.index == stop

    frames = []
    step.run(stop_when=done, output=tmp_path / "end.xdmf", on_frame=frames.append)
    result = step.solve_result()
    assert step.completed_steps == stop
    assert visits == list(range(1, stop+1))
    expected = sorted({0, *range(2, stop+1, 2), stop})
    assert [frame.index for frame in frames] == expected
    assert all(frame.should_save for frame in frames)
    np.testing.assert_allclose(step.last_output_frame_times, np.array(expected)*step.dt)
    np.testing.assert_array_equal(result.histories["accepted_increment"].values, visits)
    with pytest.raises(RuntimeError, match="terminal event"):
        step.run()


def test_one_call_terminal_result_includes_unscheduled_peak_and_field(tmp_path):
    step = _dynamic_step(implicit=False)
    step.save_every, step.history_every = 2, 4
    visits, frames = [], []

    def response(step, t):
        visits.append(t)
        return {"traction": [0., 10., 4., -1.][step.completed_steps]}

    sensor = results.history_group(response, units={"traction": "Pa"})
    solution = step.solve_result(
        output=tmp_path / "event.xdmf",
        history=sensor,
        stop_when=lambda info: sensor.current["traction"] < 0.,
        on_frame=lambda info: frames.append(info.index),
    )
    assert visits == [k*step.dt for k in range(4)]
    assert frames == [0, 2, 3]
    assert solution.metadata["transient"]["stopped_by_event"]
    assert solution.metadata["transient"]["completed_steps"] == 3
    assert sensor.maximum["traction"] == 10.
    np.testing.assert_array_equal(solution.histories["traction"].values, [0., -1.])
    np.testing.assert_array_equal(step.last_output_frame_times, np.array(frames)*step.dt)
    with pytest.raises(RuntimeError, match="before completion"):
        step.solve_result(on_frame=frames.append)
    assert frames == [0, 2, 3]


def test_implicit_does_not_ignore_explicit_callbacks():
    step = _dynamic_step(implicit=True)
    with pytest.raises(ValueError, match="require explicit"):
        step.solve_result(stop_when=lambda info: True)
    assert step.completed_steps == 0


@pytest.mark.parametrize("implicit", [False, True])
def test_standard_and_explicit_dynamics_share_probe_history(implicit):
    step = _dynamic_step(implicit=implicit)
    request = results.probe_history(
        "interior_U1",
        at=(0.75, 0.1),
        component=0,
        unit="m",
    )

    simulation = step.solve_result(history=(request,))

    assert len(simulation.histories["interior_U1"].values) == 5
    assert simulation.histories["interior_U1"].unit == "m"
    assert np.all(np.isfinite(simulation.histories["interior_U1"].values))


def test_restart_requires_same_custom_history_schema_for_continuation(tmp_path):
    request = results.history(
        "mean_temperature_dof",
        lambda accepted_step, time: np.mean(accepted_step.current.x.array),
        unit="K",
    )
    partial = _heat_step()
    partial.run(until_step=2, history=(request,))
    checkpoint = partial.save_checkpoint(tmp_path / "custom-history")

    missing_request = _heat_step()
    missing_request.load_checkpoint(checkpoint)
    with pytest.raises(RuntimeError, match="same history requests"):
        missing_request.run()

    restarted = _heat_step()
    restarted.load_checkpoint(checkpoint)
    simulation = restarted.solve_result(history=(request,))

    assert len(simulation.histories["mean_temperature_dof"].values) == 5
    np.testing.assert_allclose(
        simulation.histories["mean_temperature_dof"].abscissa,
        [0.0, 0.5, 1.0, 1.5, 2.0],
    )


def test_retention_never_deletes_the_explicit_restart_source(tmp_path):
    partial = _heat_step()
    partial.run(until_step=2)
    source = partial.save_checkpoint(tmp_path / "source")
    policy = checkpointing.every(
        1,
        directory=tmp_path / "continued",
        keep_last=1,
    )
    restarted = _heat_step(checkpoint=policy)
    restarted.load_checkpoint(source)

    result = restarted.solve_result()

    assert source.is_file()
    assert len(result.checkpoints) == 2
    assert any(
        item.metadata.get("role") == "restart_source"
        for item in result.checkpoints.values()
    )


def test_portable_transient_state_can_bypass_partition_identity(tmp_path):
    reference = _heat_step()
    reference.run()
    partial = _heat_step()
    partial.run(until_step=2)
    checkpoint = partial.save_checkpoint(tmp_path / "portable-heat", portable=True)
    metadata = json.loads(checkpoint.read_text(encoding="utf-8"))

    assert metadata["portable"] is True
    assert metadata["portable_state"]["storage"] == (
        "root_gathered_coordinate_keyed_npz"
    )
    assert metadata["portable_state_identity"]["current"]["key"] == (
        "quantized_physical_dof_coordinate_and_block_component"
    )
    # Force the loader away from the fast same-partition shard. The portable
    # identity must still restore the same accepted state and continuation.
    metadata["state_identity_by_rank"][0]["current"]["local_range"] = [-1, -1]
    checkpoint.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    restarted = _heat_step()
    restarted.load_checkpoint(checkpoint)
    restarted.run()

    np.testing.assert_allclose(restarted.current.x.array, reference.current.x.array)
    assert restarted.completed_steps == reference.completed_steps
    source = restarted.checkpoints[-1]
    assert source.portable is True
    assert "MPI partitions" in source.metadata["portability"]


def test_portable_state_bundle_roundtrips_cell_local_dpc_modes(tmp_path):
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (2, 2),
        comm=MPI.COMM_SELF,
        cell_type="quadrilateral",
    )
    mixed = fields.displacement_pressure(
        domain,
        displacement_degree=2,
        pressure_family="DPC",
        pressure_degree=1,
    )
    pressure = mixed.collapsed_pressure(name="MEAN_KIRCHHOFF_STRESS")
    expected = np.linspace(-3.0, 5.0, pressure.x.array.size)
    pressure.x.array[:] = expected
    pressure.x.scatter_forward()

    bundle = checkpointing.save_portable_state_bundle(
        tmp_path / "dpc_moments",
        state={"P": pressure},
    )
    identity = bundle["identities"]["P"]
    assert identity["key"] == "original_physical_cell_and_local_dof"
    assert identity["cell_local_layout"]["global_cells"] == 4
    assert len(identity["cell_local_layout"]["sha256"]) == 64

    pressure.x.array[:] = 0.0
    checkpointing.load_portable_state_bundle(
        tmp_path / "dpc_moments",
        state={"P": pressure},
        record=bundle["record"],
        identities=bundle["identities"],
    )
    np.testing.assert_array_equal(pressure.x.array, expected)


def test_portable_nonpointwise_fallback_rejects_shared_facet_moments():
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (2, 2),
        comm=MPI.COMM_SELF,
        cell_type="quadrilateral",
    )
    space = fem.functionspace(
        domain,
        basix.ufl.element("RT", domain.basix_cell(), 1),
    )
    flux = fem.Function(space, name="Flux")

    with pytest.raises(
        NotImplementedError,
        match="top-dimensional cell interior",
    ):
        checkpointing.function_portable_identity(flux)


def test_heat_restart_matches_uninterrupted_state_and_thermal_history(tmp_path):
    reference = _heat_step()
    reference.run()

    partial = _heat_step()
    partial.run(until_step=2)
    checkpoint = partial.save_checkpoint(tmp_path / "heat")
    restarted = _heat_step()
    restarted.load_checkpoint(checkpoint)
    result = restarted.solve_result()

    np.testing.assert_allclose(restarted.current.x.array, reference.current.x.array)
    np.testing.assert_allclose(restarted.previous.x.array, reference.previous.x.array)
    np.testing.assert_allclose(
        result.histories["thermal_content"].values,
        [item["thermal_content"] for item in reference.history_records],
    )
    assert np.all(np.diff(result.histories["thermal_content"].values) <= 0.0)
    assert np.max(np.abs(result.histories["heat_balance_residual"].values)) < 2.0e-8
    assert result.histories["applied_heat_rate"].latest == pytest.approx(1500.0)


def test_restart_can_write_a_truthful_continuation_output_segment(tmp_path):
    reference = _heat_step()
    reference.run()

    partial = _heat_step()
    partial.run(until_step=2)
    checkpoint = partial.save_checkpoint(tmp_path / "heat-output")
    restarted = _heat_step()
    restarted.load_checkpoint(checkpoint)
    result = restarted.solve_result(output=tmp_path / "continued.xdmf")

    np.testing.assert_allclose(restarted.current.x.array, reference.current.x.array)
    np.testing.assert_allclose(
        result.histories["thermal_content"].values,
        [item["thermal_content"] for item in reference.history_records],
    )
    assert result.metadata["transient"] == {
        "completed_steps": 4,
        "total_steps": 4,
        "output_start_time": 1.0,
        "output_scope": "continuation_segment",
    }
    assert result.artifacts["fields_xdmf"].is_file()
    assert result.artifacts["fields_hdf5"].is_file()
    assert "starts at time 1" in next(iter(result.fields.values())).description
    assert "Strong-temperature reactions" in (
        result.histories["heat_balance_residual"].description
    )


def test_completed_transient_refuses_to_invent_prior_output_frames(tmp_path):
    step = _heat_step()
    step.run()

    with pytest.raises(RuntimeError, match="cannot be reconstructed"):
        step.solve_result(output=tmp_path / "invented.xdmf")


def test_transient_checkpoint_detects_silent_shard_corruption(tmp_path):
    partial = _heat_step()
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(tmp_path / "integrity")
    metadata = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert metadata["schema"] == checkpointing.TRANSIENT_CHECKPOINT_SCHEMA
    assert metadata["software"]["name"] == "AgentFEM"
    assert metadata["shards"][0]["sha256"]
    shard = checkpoint.parent / metadata["shards"][0]["path"]
    with shard.open("ab") as stream:
        stream.write(b"silent-corruption")

    restarted = _heat_step()
    with pytest.raises(RuntimeError, match="shard size does not match"):
        restarted.load_checkpoint(checkpoint)


def test_transient_checkpoint_binds_time_input_identity(tmp_path):
    source_update = time.input_update(
        lambda _time: None,
        effects="rhs",
        name="pulse_force",
        identity={"kind": "pulse_force", "revision": 1},
    )
    partial = _dynamic_step(implicit=True, update_load=source_update)
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(tmp_path / "time-input")
    metadata = json.loads(checkpoint.read_text(encoding="utf-8"))

    assert metadata["schema"] == "agentfem.transient-checkpoint.v5"
    assert metadata["time_inputs"]["updates"][0]["identity"]["revision"] == 1

    incompatible_update = time.input_update(
        lambda _time: None,
        effects="rhs",
        name="pulse_force",
        identity={"kind": "pulse_force", "revision": 2},
    )
    incompatible = _dynamic_step(implicit=True, update_load=incompatible_update)
    before = incompatible.state.u.value.x.array.copy()
    with pytest.raises(ValueError, match="time inputs differs"):
        incompatible.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(incompatible.state.u.value.x.array, before)


def test_transient_checkpoint_rejects_an_unbound_time_callback(tmp_path):
    partial = _dynamic_step(
        implicit=True,
        update_load=time.input_update(
            lambda _time: None,
            effects="rhs",
            name="anonymous_force",
        ),
    )
    partial.run(until_step=1)

    with pytest.raises(ValueError, match="AFM-CHECKPOINT-TIME-001"):
        partial.save_checkpoint(tmp_path / "unbound-time-input")


def test_transient_checkpoint_v4_fails_closed_before_state_mutation(tmp_path):
    partial = _heat_step()
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(tmp_path / "v4")
    metadata = json.loads(checkpoint.read_text(encoding="utf-8"))
    metadata["schema"] = "agentfem.transient-checkpoint.v4"
    metadata.pop("time_inputs")
    checkpoint.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    restarted = _heat_step()
    before = restarted.current.x.array.copy()
    with pytest.raises(ValueError, match="does not bind the time-input"):
        restarted.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(restarted.current.x.array, before)


def test_transient_checkpoint_v1_fails_closed_before_state_mutation(tmp_path):
    partial = _heat_step()
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(tmp_path / "legacy")
    metadata = json.loads(checkpoint.read_text(encoding="utf-8"))
    metadata["schema"] = "agentfem.transient-checkpoint.v1"
    metadata["shards"] = [metadata["shards"][0]["path"]]
    metadata["state_identity_by_rank"] = [
        {
            "current": checkpointing._legacy_function_partition_identity(
                partial.current
            ),
            "previous": checkpointing._legacy_function_partition_identity(
                partial.previous
            ),
        }
    ]
    checkpoint.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    restarted = _heat_step()
    before = restarted.current.x.array.copy()
    with pytest.raises(ValueError, match="does not bind the coordinate"):
        restarted.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(restarted.current.x.array, before)


def test_portable_identity_binds_mesh_and_solution_elements():
    domain = mesh.rectangle(
        (0.0, 0.0),
        (1.0, 1.0),
        (2, 2),
        comm=MPI.COMM_SELF,
        cell_type="triangle",
    )
    linear = fields.temperature(domain, degree=1)
    quadratic = fields.temperature(domain, degree=2)

    mesh_identity = checkpointing.mesh_portable_identity(domain)
    linear_identity = checkpointing.function_portable_identity(linear)
    quadratic_identity = checkpointing.function_portable_identity(quadratic)
    partition_identity = checkpointing.function_partition_identity(linear)

    assert mesh_identity["schema"] == "agentfem.mesh-portable-identity.v2"
    assert mesh_identity["coordinate_element"]["degree"] == 1
    assert len(mesh_identity["mesh_sha256"]) == 64
    assert linear_identity["schema"] == (
        "agentfem.function-portable-identity.v2"
    )
    assert linear_identity["element_identity"]["degree"] == 1
    assert quadratic_identity["element_identity"]["degree"] == 2
    assert linear_identity != quadratic_identity
    assert partition_identity["schema"] == (
        "agentfem.function-partition-identity.v2"
    )
    assert partition_identity["coordinate_element"] == (
        mesh_identity["coordinate_element"]
    )
    assert len(partition_identity["partition_sha256"]) == 64


def test_portable_mesh_identity_distinguishes_coordinate_basis_semantics():
    reference = basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.triangle,
        3,
        lagrange_variant=basix.LagrangeVariant.gll_warped,
    )
    coordinates = np.asarray(reference.points, dtype=float)
    cells = [list(range(len(coordinates)))]

    def domain(variant):
        coordinate_element = ufl.Mesh(
            basix.ufl.element(
                "Lagrange",
                "triangle",
                3,
                shape=(2,),
                lagrange_variant=variant,
            )
        )
        return mesh.from_arrays(
            cells=cells,
            coordinates=coordinates,
            coordinate_element=coordinate_element,
            comm=MPI.COMM_SELF,
        )

    warped = checkpointing.mesh_portable_identity(
        domain(basix.LagrangeVariant.gll_warped)
    )
    equispaced = checkpointing.mesh_portable_identity(
        domain(basix.LagrangeVariant.equispaced)
    )

    # The historical digest sees the same coordinate set. The v2 scientific
    # digest also sees the active basis and must reject reuse.
    assert warped["geometry_connectivity_hash"] == (
        equispaced["geometry_connectivity_hash"]
    )
    assert warped["coordinate_element"]["variant"] == "gll_warped"
    assert equispaced["coordinate_element"]["variant"] == "equispaced"
    assert warped["mesh_sha256"] != equispaced["mesh_sha256"]


def test_transient_checkpoint_rejects_a_different_time_contract(tmp_path):
    partial = _dynamic_step(implicit=True)
    partial.run(until_step=1)
    checkpoint = partial.save_checkpoint(tmp_path / "contract")
    incompatible = _dynamic_step(implicit=True)
    incompatible.dt = 2.0e-4

    with pytest.raises(ValueError, match="time increment differs"):
        incompatible.load_checkpoint(checkpoint)


def test_portable_coordinate_keys_admit_one_unique_quantization_neighbour():
    stored = np.asarray(((100, 200), (300, 400)), dtype=np.int64)
    local = np.asarray(((101, 199), (300, 400)), dtype=np.int64)

    indices = checkpointing._portable_key_indices(
        stored,
        local,
        key_mode="quantized_physical_dof_coordinate_and_block_component",
        coordinate_columns=2,
        field_name="U",
    )

    assert indices == [0, 1]


def test_portable_coordinate_keys_reject_ambiguous_or_noncoordinate_recovery():
    stored = np.asarray(((100, 200), (102, 200)), dtype=np.int64)
    local = np.asarray(((101, 200),), dtype=np.int64)

    with pytest.raises(ValueError, match="candidates=2"):
        checkpointing._portable_key_indices(
            stored,
            local,
            key_mode="quantized_physical_dof_coordinate_and_block_component",
            coordinate_columns=2,
            field_name="U",
        )
    with pytest.raises(ValueError, match="lacks a local dof coordinate"):
        checkpointing._portable_key_indices(
            stored,
            local,
            key_mode="original_physical_cell_and_local_dof",
            coordinate_columns=2,
            field_name="P",
        )


@pytest.mark.parametrize(
    "stored, local, message",
    [
        ([(100, 200), (100, 200)], [(100, 200)], "duplicate keys"),
        ([(100, 200)], [(100, 200), (101, 200)], "many-to-one"),
    ],
)
def test_portable_coordinate_keys_reject_noninjective_mapping(stored, local, message):
    with pytest.raises(ValueError, match=message):
        checkpointing._portable_key_indices(
            np.asarray(stored, dtype=np.int64),
            np.asarray(local, dtype=np.int64),
            key_mode="quantized_physical_dof_coordinate_and_block_component",
            coordinate_columns=2,
            field_name="U",
        )
