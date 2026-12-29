# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Public explicit route, transaction boundaries and common failure controls."""

import sys

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import amplitudes, checkpointing, constitutive, fields, mesh, models
from agentfem import state, step_providers, studies, time
from agentfem.mechanics._resident_solid import ResidentSolid


def _j2(yield_stress=.2):
    law = constitutive.J2LinearIsotropicHardening(100., .25, yield_stress, 2.)
    return constitutive.explicit_small_strain_j2(law, density=1.)


def _cube(cell="tetrahedron", law=None):
    domain = mesh.cuboid((0.,)*3, (1.,)*3, (1, 1, 1), comm=MPI.COMM_SELF, cell_type=cell)
    model = models.create(mesh=domain, study=studies.dynamic_solid(dimension=3, method="explicit"))
    u = model.field(fields.displacement(domain, degree=1))
    model.material(law or _j2())
    model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1))
    model.nodal_force((1., 0., 0.), at=(1., 1., 1.))
    return model, u


def _options(window=7, **options):
    return dict(dt=.002, steps=23, progress=False,
                execution_kernel=time.ResidentExecution(window=window, **options))


def _step(**changes):
    model, u = _cube()
    return model.step(target=u, **(_options() | changes))


def test_auto_resident_cold_stays_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTFEM_STATE_HOME", str(tmp_path))
    model, u = _cube()
    options = _options(capture=True)
    check = step_providers.step_capability(model, target=u, options=options)
    assert check["ready"] and check["compute"]["selected"] == "cpu"
    assert not check["execution"]["requested"]["capture"]
    step = model.step(target=u, **options)
    assert step.execution_context.compute == check["compute"]
    assert step.solve_result().metadata["resident_execution"]["executed_device"] == "cpu"
    assert options["execution_kernel"].device == "auto" and options["execution_kernel"].capture
    with pytest.raises(ValueError, match="explicit_kernel"):
        _step(compute="gpu", execution_kernel=time.ResidentExecution(device="cpu"))


def test_ordinary_resident_evidence_is_specific_to_the_wave_and_cadence(tmp_path, monkeypatch):
    from agentfem import _compute_learning, _compute_profile
    monkeypatch.setenv("AGENTFEM_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(_compute_learning, "available", lambda resident: resident)
    monkeypatch.setattr(_compute_learning, "_runtime_loaded", lambda resident: True)
    monkeypatch.setattr(_compute_profile, "_accelerator", lambda: {"status": "unavailable"})

    def build(speed=.001, **options):
        model, u = _cube(law=constitutive.isotropic_elastic(young=1., poisson=0., density=1.))
        model.loads.clear()
        initial = state.second_order_state(u)
        initial.v.x.array[::3] = speed * initial.v.function_space.tabulate_dof_coordinates()[:, 0]
        return model.step(target=u, state=initial, **_options(capture=True), **options)

    for i in range(2):
        step = build()
        assert step.execution_context.compute["observations"] == i
        result = step.solve_result()
        assert result.metadata["compute_observation"]["status"] == "recorded"
        assert result.metadata["resident_execution"]["completed"] == 23
    assert build().execution_context.compute["reason"] == "device_unavailable"
    assert build(.002).execution_context.compute["observations"] == 0
    changed = build(save_every=6)
    assert changed.execution_context.compute["observations"] == 0
    assert changed.solve_result().metadata["compute_observation"]["status"] == "recorded"
    assert build(save_every=6).execution_context.compute["observations"] == 1
    assert build().execution_context.compute["observations"] == 2
    assert "observations" not in _step().execution_context.compute


@pytest.mark.parametrize("contact", [True, False])
def test_resident_learning_checks_friction_and_material_history(tmp_path, monkeypatch, contact):
    from pathlib import Path
    from agentfem import _compute_learning as auto, _compute_profile as profile
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "validation/portability"))
    import verify_resident_project as rp
    monkeypatch.setenv("AGENTFEM_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(auto, "available", lambda resident: resident)
    monkeypatch.setattr(profile, "_accelerator", lambda: {"status": "unavailable"})

    def build(sliding=True):
        kernel = time.ResidentExecution(capture=True)
        return rp._impact_step(kernel, sliding=sliding) if contact else rp._step(rp.J2, kernel)

    first = build().solve_result()
    assert first.metadata["compute_observation"]["status"] == "recorded"
    if contact:
        assert build(False).execution_context.compute["observations"] == 0
        assert np.sum(first.field("CFRIC_WORK")) > 0.
    else:
        np.testing.assert_allclose(first.field("STATE_PEEQ"), rp._reference(rp.J2)[2], atol=1.e-12)
    step = build()
    assert step.execution_context.compute["observations"] == 1
    collect = auto._observables

    def corrupt(step, result, *args):
        key = "CFRIC_WORK" if contact else "STATE_PEEQ"
        return [x + 1. if x is result.field(key) else x for x in collect(step, result, *args)]

    monkeypatch.setattr(auto, "_observables", corrupt)
    assert step.solve_result().metadata["compute_observation"]["status"] == "rejected"
    assert build().execution_context.compute["reason"] == "observation_rejected"


def test_resident_profile_depends_on_initial_state_and_output_cadence():
    from agentfem import _compute_profile as profile

    def signature(velocity, cadence):
        model, u = _cube()
        initial = state.second_order_state(u)
        initial.v.x.array[::3] = velocity * initial.v.function_space.tabulate_dof_coordinates()[:, 0]
        token = profile._measuring.set(True)
        try:
            step = model.step(target=u, state=initial, compute="cpu", save_every=cadence, **_options())
        finally:
            profile._measuring.reset(token)
        return step.execution_context.compute["workload"]

    key = signature(.001, 6)
    assert key == signature(.001, 6)
    assert key != signature(.002, 6)
    assert key != signature(.001, 12)


def _match(a, b):
    assert a.completed_steps == b.completed_steps
    assert a.accepted_times == b.accepted_times
    for name, values in a.residual.latest.items():
        np.testing.assert_array_equal(values, b.residual.latest[name], err_msg=name)


def test_inspection_has_no_advancement_or_optional_framework(monkeypatch):
    model, u = _cube()
    monkeypatch.setitem(sys.modules, "torch", None)
    query = step_providers.step_capability(model, target=u, options=_options())
    assert query["ready"] and query["execution"]["device"] == "cpu"
    assert not model.steps and not np.any(u.value.x.array)
    step = model.step(target=u, **_options())
    assert step.residual.description() == query["execution"]
    step.run()
    assert step.residual.summary()["measurements"]["committed_windows"] == 4
    assert step.accepted_times == [i*step.dt for i in range(1, step.steps+1)]
    events = [e for e in step.execution_events if e.kind == "time_increment"]
    assert [e.increment for e in events] == list(range(1, 24))
    assert [e.time for e in events] == step.accepted_times


@pytest.mark.parametrize("options,reason", [
    (_options(state_budget_bytes=1), "budget"),
    (_options(device="cuda"), "PyTorch"),
    (_options() | dict(dt=.1), "limit"),
    (_options() | dict(steps=True), "integer"),
    (_options() | dict(history_every=0), "positive"),
])
def test_inspection_and_lowering_reject_same_request(monkeypatch, options, reason):
    monkeypatch.setitem(sys.modules, "torch", None)
    model, u = _cube()
    query = step_providers.step_capability(model, target=u, options=options)
    assert not query["ready"]
    assert reason in query["readiness_issues"][0]["message"]
    with pytest.raises((RuntimeError, ValueError, MemoryError), match=reason):
        model.step(target=u, **options)
    assert not model.steps and not np.any(u.value.x.array)


def test_boundaries_callbacks_restart_and_rejection(tmp_path):
    control = _step(execution_kernel=time.ResidentExecution(window=1))
    control.run()
    step = _step(checkpoint=checkpointing.every(6, directory=tmp_path, final=False))
    step.run()
    _match(step, control)
    assert len(step.checkpoints) == 3
    assert step.residual.body.storage.stats["committed_windows"] == 4
    resumed = _step()
    resumed.load_checkpoint(step.checkpoints[1].path)
    assert resumed.completed_steps == 12
    resumed.run()
    _match(resumed, control)
    seen = []

    def check(info, current):
        seen.append(info.index)
        assert info.index == callback.completed_steps
        np.testing.assert_array_equal(current.u.x.array, callback.residual.latest["u"].ravel())
    callback = _step(print_every=3)
    callback.run(progress=check)
    assert seen == [1, 3, 6, 9, 12, 15, 18, 21, 23]
    _match(callback, control)


def test_preflight_never_copies_history_for_a_checkpoint(monkeypatch):
    from agentfem.time._resident_state import WindowStorage

    def unexpected(*_):
        pytest.fail("preflight copied an observation")

    monkeypatch.setattr(WindowStorage, "read", unexpected)
    model, u = _cube("hexahedron")
    report = step_providers.step_capability(model, target=u, options=_options())
    assert report["ready"] and report["execution"]["state_bytes"] > 0


def test_unobserved_windows_only_read_nodal_state_and_residual():
    step = _step()
    stats = step.residual.body.storage.stats
    initial = stats["output_bytes"]
    step.run()
    latest = step.residual.latest
    nodal = sum(latest[k].nbytes for k in ("u", "v", "a", "residual"))
    # Reactions are formed on the host from the residual and acceleration.
    final = sum(v.nbytes for k, v in latest.items() if k != "reaction")
    assert stats["committed_windows"] == 4
    assert stats["output_bytes"] - initial == 3 * nodal + final
    assert stats["deferred_windows"] == 3
    assert stats["deferred_bytes"] == 3 * (final - nodal)
    assert all(not v.flags.writeable for v in latest.values())

    control = _step()
    control.run(progress=lambda info, current: None)
    assert control.residual.body.storage.stats["deferred_windows"] == 0
    _match(step, control)


@pytest.mark.parametrize("make", [_step, lambda: _stretch("hexahedron")], ids=["J2", "fiber"])
def test_late_failure_preserves_unobserved_window_and_checkpoint(tmp_path, monkeypatch, make):
    step = make()
    op = step.residual
    reference = make()
    reference.run(until_step=14)
    read = op.body.storage.read

    def reject(value):
        if op.body.completed == 14:
            raise MemoryError("host transfer failed")
        return read(value)

    with monkeypatch.context() as patch:
        patch.setattr(op.body.storage, "read", reject)
        with pytest.raises(MemoryError, match="host transfer"):
            step.run()
    assert op.body.storage.stats["deferred_windows"] == 2
    _match(step, reference)
    assert op.snapshot()["output_hash"] == reference.residual.snapshot()["output_hash"]
    path = step.save_checkpoint(tmp_path / "previous")
    resumed = make()
    resumed.load_checkpoint(path)
    reference.run()
    resumed.run()
    _match(resumed, reference)


def test_hidden_nonfinite_observation_rejects_window(monkeypatch):
    step = _stretch("hexahedron")
    op = step.residual
    original = op.body.material.energy

    def invalid(gradient, history):
        values = original(gradient, history)
        if op.body.completed == 14:
            values[-1] = np.nan
        return values

    with monkeypatch.context() as patch:
        patch.setattr(op.body.material, "energy", invalid)
        with pytest.raises(FloatingPointError, match="Nonfinite"):
            step.run()
    reference = _stretch("hexahedron")
    reference.run(until_step=14)
    _match(step, reference)
    reference.run()
    step.run()
    _match(step, reference)


def test_failed_observer_discards_only_unpublished_window(tmp_path):
    step = _step()
    step.run(until_step=11)
    accepted = step.residual.snapshot()
    times = step.accepted_times.copy()

    def fail(info, current):
        raise OSError("output unavailable")

    with pytest.raises(OSError, match="output unavailable"):
        step.run(progress=fail)
    assert step.accepted_times == times and step.completed_steps == 11
    assert step.residual.snapshot()["checksum"] == accepted["checksum"]
    assert step.residual.body.storage.stats["rejected_windows"] == 1
    step.run()
    control = _step()
    control.run()
    _match(step, control)


@pytest.mark.parametrize("nested", ["run", "load", "missing", "save", "advance"])
def test_reentrant_observers_cannot_overwrite_rollback_bank(tmp_path, nested):
    source = _step()
    source.run(until_step=9)
    saved = source.save_checkpoint(tmp_path / "source")
    step = _step(print_every=1)
    step.run(until_step=3)
    before = step.residual.snapshot()

    def reenter(info, current):
        if nested == "run":
            step.run(until_step=info.index+1, progress=False)
        elif nested == "save":
            step.save_checkpoint(tmp_path / "unpublished")
        elif nested == "advance":
            step.residual.body.advance(step.dt, 1)
        else:
            step.load_checkpoint(saved if nested == "load" else tmp_path / "missing")

    with pytest.raises(RuntimeError, match="re-enter"):
        step.run(progress=reenter)
    assert not (tmp_path / "unpublished").exists()
    assert step.completed_steps == step.residual.body.completed == 3
    after = step.residual.snapshot()
    assert after["checksum"] == before["checksum"]
    assert after["output_hash"] == before["output_hash"]
    step.run()
    source.run()
    _match(step, source)


@pytest.mark.parametrize("fault", ["frame", "retention", "checkpoint"])
def test_durable_io_failure_does_not_rewind_an_accepted_station(tmp_path, monkeypatch, fault):
    """An unsuccessful field write cannot make the last durable restart look newer."""
    from agentfem.results._series_observation import ObservedSeries

    policy = checkpointing.every(6, directory=tmp_path / "checkpoints", keep_last=1)
    step = _step(save_every=6, checkpoint=policy)
    reference = _step()
    reference.run(until_step=12)

    def fail(*args, **kwargs):
        raise OSError(f"{fault} storage failed")

    step.run(until_step=6)
    with monkeypatch.context() as patch:
        if fault == "frame":
            write = ObservedSeries.write_fields

            def write_frame(writer, t, *fields):
                if t == 12*step.dt:
                    fail()
                write(writer, t, *fields)

            patch.setattr(ObservedSeries, "write_fields", write_frame)
        elif fault == "retention":
            patch.setattr(checkpointing, "_remove_transient_checkpoint", fail)
        else:
            patch.setattr(step, "save_checkpoint", fail)
        with pytest.raises(OSError, match=f"{fault} storage failed"):
            step.run(output=tmp_path / "interrupted.xdmf")
    _match(step, reference)
    assert step.residual.body.storage.stats["committed_windows"] == 2
    assert step.residual.body.storage.stats["rejected_windows"] == 0
    assert not (tmp_path / "interrupted.xdmf").exists()
    resumed = _step()
    resumed.load_checkpoint(step.checkpoints[-1].path)
    assert resumed.completed_steps == (6 if fault == "checkpoint" else 12)
    step.run()
    resumed.run()
    reference.run()
    _match(step, reference)
    _match(resumed, reference)


def test_restart_rejects_changed_law_and_recovers_prior_bank(tmp_path):
    original = _step()
    original.run(until_step=11)
    path = original.save_checkpoint(tmp_path / "state")
    model, u = _cube(law=_j2(.21))
    other = model.step(target=u, **_options())
    other.run(until_step=8)
    before = other.residual.snapshot()
    with pytest.raises(ValueError, match="identity|Incompatible|different|match"):
        other.load_checkpoint(path)
    assert other.completed_steps == 8
    assert before["checksum"] == other.residual.snapshot()["checksum"]
    other.run()


@pytest.mark.parametrize("device", ["cpu", "torch-cpu"])
def test_shared_state_banks_and_failed_publication(device, monkeypatch):
    if device != "cpu":
        pytest.importorskip("torch")
    xyz = np.vstack((np.zeros(3), np.eye(3)))
    args = dict(xyz=xyz, velocity=.2*xyz, density=2., cells=np.array([[0, 1, 2, 3]]),
                law=_j2().provider.material, device=device)
    body = ResidentSolid(**args)
    store = body.storage

    def ids():
        return set(map(id, (*store.accepted, *store.spare)))

    original_ids = ids()
    before = store.stats["input_arrays"]
    for _ in range(18):
        body.advance(.002, 3)
        assert ids() == original_ids
    assert store.stats["input_arrays"] == before
    saved = body.snapshot()
    assert saved["fields"]["peeq"][0] > 0
    with monkeypatch.context() as patch:
        def fail(_):
            raise MemoryError("Readback failed")
        patch.setattr(store, "read", fail)
        with pytest.raises(MemoryError, match="Readback"):
            body.advance(.002, 4)
    assert body.snapshot()["checksum"] == saved["checksum"]
    body.advance(.002, 4)
    expected = body.snapshot()
    body.restore(saved)
    assert ids() == original_ids
    body.advance(.002, 4)
    assert body.snapshot()["checksum"] == expected["checksum"]
    saved["fields"]["plastic"][0, 0, 0] += 1.
    with pytest.raises(ValueError, match="checksum"):
        body.restore(saved)
    with pytest.raises(ValueError, match="Incompatible"):
        ResidentSolid(**(args | {"xyz": 2.*xyz})).restore(expected)
    with pytest.raises(ValueError, match="original time"):
        body.advance(.003, 3)


def _parallel_bars(cell, ratio=.2):
    d = mesh.cuboid((0.,)*3, (1.,)*3, (1, 2, 1), comm=MPI.COMM_SELF, cell_type=cell)
    m = models.create(mesh=d, study=studies.dynamic_solid(dimension=3, method="explicit"))
    u = m.field(fields.displacement(d))
    regions = mesh.partition_cells(d, lower=lambda x: x[1] <= .5, upper=lambda x: x[1] > .5)
    viscous = constitutive.isotropic_generalized_maxwell(
        instantaneous_young_modulus=80., instantaneous_poisson_ratio=.2,
        shear_relaxation_ratios=[ratio], relaxation_times=[.02], density=2.)
    m.material(_j2(), region=regions.lower)
    m.material(viscous, region=regions.upper)
    left = mesh.face(d, axis="x", value=0., tag=1)
    right = mesh.face(d, axis="x", value=1., tag=2)
    m.fix(u, on=left)
    m.fix(u, on=right, components=(1, 2))
    m.prescribe(u, amplitudes.quintic_step(0., .02, end_time=.03), on=right, component=0)
    return m.step(target=u, **_options()), viscous


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_grouped_motion_matches_dense_across_replayed_windows(device):
    if device != "cpu":
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("Optional NVIDIA hardware")
    xyz = np.vstack((np.zeros(3), np.eye(3)))
    ids = np.array([0, 1, 2, 3, 6, 9])
    groups = np.array([0, 0, 0, 1, 2, 1])
    args = dict(xyz=xyz, velocity=np.zeros_like(xyz), density=2., cells=np.array([[0, 1, 2, 3]]),
                law=_j2().provider.material, device=device, constrained=ids)
    dense = ResidentSolid(**args)
    compact = ResidentSolid(**args, motion_groups=groups)
    rng = np.random.default_rng(500)
    # Output and checkpoints regularly split the nominal window, including one-step tails.
    sizes = (9, 9, 6, 5, 1, 9, 6)
    stats = compact.storage.stats
    initial_bytes = stats["input_bytes"]
    for size in sizes:
        values = rng.uniform(-.002, .002, (size, 3, 3))
        values[:, 0] = 0.
        reference = dense.advance(.002, size, motion=values[:, groups])
        sampled = compact.advance(.002, size, motion=values, capture=device == "cuda")
        assert sampled.keys() == reference.keys()
        for field, expected in reference.items():
            np.testing.assert_array_equal(sampled[field], expected, err_msg=field)
    assert stats["input_bytes"] - initial_bytes == sum(sizes) * 3 * 3 * 8
    if device != "cpu":
        assert stats["motion_allocations"] == 1
    if device == "cuda":
        assert stats["graph_captures"] == 2 and stats["graph_hits"] == len(sizes) - 2
    with pytest.raises(ValueError, match="motion"):
        compact.advance(.002, 9, motion=values[:, groups])
    assert compact.completed == 45


def test_motion_window_copies_only_independent_histories():
    from agentfem.time.explicit import _prescribed_kinematics

    step, _ = _parallel_bars("hexahedron")
    motion = step.residual.motion
    stats = step.residual.body.storage.stats
    initial_bytes = stats["input_bytes"]
    step.run(until_step=7)
    # One stationary history and one moving history. No host cursor transfer.
    assert stats["input_bytes"] - initial_bytes == 7 * 2 * 3 * 8
    window = motion.window(0, 7, step.dt)
    assert window.shape == (7, 2, 3)
    for k, frame in enumerate(window, 1):
        dense = _prescribed_kinematics(motion.assets, time=k*step.dt, dt=step.dt)
        np.testing.assert_array_equal(dense.dofs, motion.indices)
        np.testing.assert_array_equal(frame[motion.mapping, 1:], dense.values[:, [2, 1]])


@pytest.mark.parametrize("conflict", [False, True])
def test_overlapping_motion_checks_the_entire_window_before_commit(conflict):
    m, u = _cube()
    right = mesh.face(u.function_space.mesh, axis="x", value=1., tag=2)
    for delta in (0., .001 if conflict else 0.):
        amp = amplitudes.quintic_step(0., .02 + delta, start_time=.015, end_time=.03)
        m.prescribe(u, amp, on=right, component=0)
    step = m.step(target=u, **_options())
    step.run(until_step=6)
    saved = step.state.u.x.array.copy()
    if conflict:
        with pytest.raises(ValueError, match="Conflicting prescribed"):
            step.run(until_step=10)
        assert step.completed_steps == step.residual.body.completed == 6
        np.testing.assert_array_equal(saved, step.state.u.x.array)
    else:
        step.run()
        x = u.function_space.tabulate_dof_coordinates()
        assert np.all(step.state.u.x.array.reshape(-1, 3)[np.isclose(x[:, 0], 1.), 0] == .02)


@pytest.mark.parametrize("cell", ["tetrahedron", "hexahedron"])
def test_regions_one_strain_two_histories_and_shared_reactions(cell, tmp_path):
    step, viscous = _parallel_bars(cell)
    result = step.solve_result()
    data = step.residual.latest
    assert data["R0_peeq"].min() > 0 and data["R1_dissipated_energy"].min() > 0
    assert "S" in result.fields and "RF" in result.fields
    assert len(data["stress"]) == (12 if cell == "tetrahedron" else 16)
    ids = [result.field(f"STATE_R{i}_POINT_IDS") for i in range(2)]
    stress = result.field("S").reshape(-1, 3, 3)
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(stress)))
    np.testing.assert_array_equal(result.field("STATE_R0_PEEQ"), data["R0_peeq"])
    np.testing.assert_array_equal(result.field("STATE_R1_DISSIPATED_ENERGY"), data["R1_dissipated_energy"])
    law = _j2().provider.material
    j = z = None
    for t in step.accepted_times:
        a = min(t/.03, 1.)
        strain = np.diag([.02*(10*a**3 - 15*a**4 + 6*a**5), 0., 0.])
        j = law.update(strain, None if j is None else j.state)
        z = viscous.update(viscous.initial_state() if z is None else z.state_new, strain, step.dt)
    for points, expected in zip(ids, (j.stress, z.stress), strict=True):
        np.testing.assert_allclose(stress[points], np.broadcast_to(expected, stress[points].shape),
                                   rtol=1.e-12, atol=1.e-12)
    left = np.isclose(step.state.u.function_space.tabulate_dof_coordinates()[:, 0], 0.)
    np.testing.assert_allclose(data["reaction"][left, 0].sum(),
                               -.5*(j.stress[0, 0] + z.stress[0, 0]), atol=1.e-12, rtol=1.e-12)
    part, _ = _parallel_bars(cell)
    part.run(until_step=12)
    path = part.save_checkpoint(tmp_path/cell)
    resumed, _ = _parallel_bars(cell)
    resumed.load_checkpoint(path)
    resumed.run()
    _match(resumed, step)


def _impact(penalties, *, bound=.05, device="cpu", friction=0., refresh=False, window=17):
    """Separate reference meshes. Initial coasting reaches the surface after .05 s."""
    from agentfem import interfaces, boundary_models

    lower = np.indices((2, 2, 2))[::-1].reshape(3, 8).T.astype(float)
    upper = lower * [.5, .5, 1.] + [.25, .25, 1.005]
    coords = np.vstack((lower, upper))
    d = mesh.from_arrays(coordinates=coords, cells=np.arange(16).reshape(2, 8),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    m = models.create(mesh=d, study=studies.dynamic_solid(dimension=3, method="explicit"))
    u = m.field(fields.displacement(d, degree=1))
    m.material(constitutive.isotropic_elastic(young=100., poisson=.0, density=1.))
    xyz = u.value.function_space.tabulate_dof_coordinates()
    order = np.array([np.argmin(np.linalg.norm(xyz-x, axis=1)) for x in coords])
    nodes = order[[8, 10, 11, 9]], order[[4, 5, 7, 6]]
    secondary, primary = (interfaces.reference_trace(
        xyz[ids], np.arange(4).reshape(1, 4), topology="quadrilateral",
        geometry="bilinear", tolerance=1.e-10) for ids in nodes)
    for i, penalty in enumerate(penalties):
        m.add_boundary_model(boundary_models.deformable_contact_pair(
            secondary, primary, name=f"contact_{i}", penalty=penalty, search_radius=.2,
            friction=friction, slip_speed=1. if friction else None,
            secondary_dofs=nodes[0], primary_dofs=nodes[1], candidate_nodes=np.ones(4, bool)))
    fields0 = state.second_order_state(u)
    fields0.v.x.array.reshape(-1, 3)[order[8:], 2] = -.1
    if friction:
        fields0.v.x.array.reshape(-1, 3)[order[8:], 0] = .02
    return m.step(target=u, dt=.001, steps=82, state=fields0, progress=False,
                  execution_kernel=time.ResidentExecution(device=device, window=window, adaptive_search=refresh),
                  **(dict(contact_motion_limit=bound) if penalties else {}))


def test_coupled_contact_composition_and_restart(tmp_path):
    single = _impact([120.])
    double = _impact([40., 80.])
    free = _impact([])
    single.run()
    free.run()
    double.run(until_step=65)
    checkpoint = double.save_checkpoint(tmp_path / "pair")
    resumed = _impact([40., 80.])
    resumed.load_checkpoint(checkpoint)
    resumed.run()
    double.run()
    _match(resumed, double)
    f = double.residual.latest
    assert (f["gaps"] < 0.).all()
    assert f["contact_energy"].sum() > 0.
    assert not np.allclose(f["u"], free.residual.latest["u"])
    for key in ("u", "v", "a", "stress", "residual"):
        np.testing.assert_allclose(f[key], single.residual.latest[key], rtol=2.e-10, atol=2.e-12)
    np.testing.assert_allclose(f["residual"].sum(axis=0), 0., atol=2.e-13)
    mass = double.residual.body.elements.mass
    np.testing.assert_allclose(mass @ f["v"], [0., 0., -.025], atol=2.e-13)
    np.testing.assert_allclose(f["contact_force"][:4]*2, f["contact_force"][4:], atol=2.e-13)


def test_contact_rejection_after_onset_preserves_checkpoint(tmp_path):
    step = _impact([120.], bound=.006)
    step.run(until_step=52)
    released = step.residual.snapshot()
    assert np.min(released["output"]["gaps"]) < 0.
    with pytest.raises(ValueError, match="Rejected window"):
        step.run()
    assert step.completed_steps == 52
    assert step.residual.snapshot()["checksum"] == released["checksum"]
    disk = step.save_checkpoint(tmp_path/"recovered")
    check = _impact([120.], bound=.006)
    check.load_checkpoint(disk)
    check.run(until_step=55)
    step.run(until_step=55)
    _match(step, check)


def test_corrupting_final_callback_never_writes_its_frame(tmp_path):
    from xml.etree import ElementTree
    step = _step(save_every=1)

    def mutate(info, current):
        if info.index == step.steps:
            current.u.x.array[:] = 1.

    with pytest.raises(ValueError, match="Nodal fields"):
        step.run(output=tmp_path / "run.xdmf", progress=mutate)
    assert step.completed_steps == step.steps - 1
    for path in tmp_path.glob("*.xdmf"):
        times = [float(t.attrib["Value"]) for t in ElementTree.parse(path).iter("Time")]
        assert not times or max(times) <= step.completed_steps * step.dt
    step.run()
    reference = _step()
    reference.run()
    _match(reference, step)
    step.state.u.x.array[:] = 1.
    with pytest.raises(ValueError, match="Nodal fields"):
        step.solve_result()


def test_mesh_and_time_identity_apply_to_execution_restart_and_result(tmp_path):
    step = _step()
    step.run(until_step=4)
    step.dt *= 1.05
    with pytest.raises(ValueError, match="Time grid"):
        step.save_checkpoint(tmp_path / "bad")
    step.dt = .002
    step.accepted_times[0] = 0.
    with pytest.raises(ValueError, match="Time grid"):
        step.run()
    step.accepted_times[0] = step.dt
    step.state.u.function_space.mesh.geometry.x[:, 0] *= 2.
    with pytest.raises(ValueError, match="mesh changed"):
        step.run(output=tmp_path / "bad.xdmf")
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="mesh changed"):
        step.solve_result()


def test_restart_replaces_stream_and_rebuilds_accepted_vectors(tmp_path):
    source = _step()
    source.run()
    path = source.save_checkpoint(tmp_path / "end")
    step = _step()
    step.run(output=tmp_path / "earlier.xdmf", until_step=6)
    step.load_checkpoint(path)
    assert not step.last_output_fields
    for name in ("", "_start_time", "_backend", "_layout", "_frame_times"):
        assert getattr(step, "last_output"+name) is None
    np.testing.assert_array_equal(step.integrator.last_residual_owned, source.integrator.last_residual_owned)
    step.state.commit()
    step.solve_result()
    _match(step, source)
    np.testing.assert_array_equal(step.state.v_mid.x.array, step.state.v.x.array)


@pytest.mark.parametrize("change", ["completed", "field", "dt"])
def test_restore_rejects_disagreement_between_streams(change, tmp_path, monkeypatch):
    source = _step()
    source.run(until_step=9)
    path = source.save_checkpoint(tmp_path / "mismatch")
    load = checkpointing.load_transient_checkpoint

    def corrupt(*args, **kwargs):
        metadata = load(*args, **kwargs)
        if change == "completed":
            metadata["completed_steps"] -= 1
        elif change == "field":
            kwargs["state"]["velocity"].x.array[:] = 42.
        else:
            auxiliary = metadata["auxiliary_state"]["residual"]
            test = _step(dt=.001)
            test.run(until_step=9)
            auxiliary.update(test.residual.snapshot())
        return metadata

    target = _step()
    target.run(until_step=3)
    before = target.residual.snapshot()
    monkeypatch.setattr(checkpointing, "load_transient_checkpoint", corrupt)
    with pytest.raises((ValueError, RuntimeError), match="resident window"):
        target.load_checkpoint(path)
    assert target.completed_steps == 3
    assert before["checksum"] == target.residual.snapshot()["checksum"]
    target.run(until_step=9)
    _match(source, target)


def test_policy_errors_do_not_touch_initial_state(tmp_path):
    from agentfem.results import OutputPlan
    model, u = _cube()
    user = state.second_order_state(u)
    for options in (dict(checkpoint=checkpointing.every(6, directory=tmp_path, portable=True)),
                    dict(checkpoint=123), dict(output=OutputPlan(tmp_path, None)),
                    dict(history_every=None), dict(history=(object(),))):
        request = dict(**_options(), state=user, **options)
        summary = step_providers.step_capability(model, target=u, options=request)
        assert not summary["ready"] and summary["readiness_issues"]
        with pytest.raises((ValueError, TypeError)):
            model.step(target=u, **request)
        assert not np.any(user.a.x.array) and not model.steps
    step = model.step(target=u, state=user, **_options())
    step.run()
    assert step.completed_steps == step.steps


def test_installed_path_preserves_spatial_and_temporal_second_order():
    from validation.portability.verify_resident_wave import axial_mode

    space = [axial_mode(n, 128, time.ResidentExecution(window=13))["continuum_error"]
             for n in (4, 8, 16)]
    temporal = [axial_mode(4, count, time.ResidentExecution(window=7))["temporal_error"]
                for count in (16, 32, 64)]
    for errors in (space, temporal):
        orders = np.log2(np.array(errors[:-1]) / errors[1:])
        np.testing.assert_allclose(orders, 2., rtol=0., atol=.08)


def test_wave_qualification_compares_complete_cpu_runs_without_torch(monkeypatch):
    from validation.portability.verify_resident_wave import qualify
    monkeypatch.setitem(sys.modules, "torch", None)
    row, = qualify("cpu", divisions=(4,), repeats=1)["rows"]
    assert set(row["first_ms"]) == set(row["median_ms"]) == {"ordinary", "resident"}
    runs = row["runs"]["resident"]
    assert len({r["execution"]["trial_id"] for r in runs}) == 2
    assert all(r["verified"] and len(r["frame_errors"]) == 4 for r in runs)


def test_sliding_output_and_checkpoint_preserve_accumulated_dissipation(tmp_path):
    step = _impact([40., 80.], friction=.3)
    step.run(until_step=60)
    first = step.residual.latest["friction_work"].copy()
    path = step.save_checkpoint(tmp_path / "sliding")
    restarted = _impact([40., 80.], friction=.3)
    restarted.load_checkpoint(path)
    result = restarted.solve_result()
    step.run()
    _match(restarted, step)
    assert np.all(first > 0.) and np.all(result.field("CFRIC_WORK") > first)
    assert np.all(result.field("CFT")[:, 0] < 0.)
    assert np.all(result.field("COPEN") < 0.)
    np.testing.assert_allclose(result.field("CF").sum(axis=0),
                               step.residual.latest["contact_force"].sum(axis=0))
    np.testing.assert_allclose(step.residual.latest["residual"].sum(axis=0), 0., atol=3.e-12)
    assert step.residual.description()["friction"]


def _stretch(cell, strain=.12):
    d = mesh.cuboid((0.,)*3, (1.,)*3, (1, 1, 1), comm=MPI.COMM_SELF, cell_type=cell)
    m = models.create(mesh=d, study=studies.dynamic_solid(dimension=3, method="explicit"))
    u = m.field(fields.displacement(d))
    matrix = constitutive.neo_hookean(young=75., poisson=.25, density=2.)
    m.material(constitutive.fiber_damage(matrix=matrix, directions=((1., 0., 0.),),
                                        stiffness=(100.,), onset_energy=(.005,), failure_energy=(.05,)))
    left = mesh.face(d, axis="x", value=0., tag=1)
    right = mesh.face(d, axis="x", value=1., tag=2)
    m.fix(u, on=left)
    m.fix(u, on=right, components=(1, 2))
    m.prescribe(u, amplitudes.quintic_step(0., strain, end_time=.003), on=right, component=0)
    opts = _options() | dict(dt=.0001, steps=40)
    query = step_providers.step_capability(m, target=u, options=opts)
    assert query["ready"] and query["execution"]["kinematics"] == "finite_strain"
    return m.step(target=u, **opts)


@pytest.mark.parametrize("cell", ["tetrahedron", "hexahedron"])
def test_finite_work_conjugate_measures_reactions_and_restart(cell, tmp_path):
    step = _stretch(cell)
    step.run(until_step=15)
    assert np.all((step.residual.latest["damage"] > 0.) & (step.residual.latest["damage"] < 1.))
    path = step.save_checkpoint(tmp_path / "damage")
    resumed = _stretch(cell)
    resumed.load_checkpoint(path)
    result = resumed.solve_result()
    step.run()
    _match(resumed, step)
    a = 1.12
    stretch = np.diag([a, 1., 1.])
    piola = np.diag([30*(a-1/a)+30*np.log(a)/a, 30*np.log(a), 30*np.log(a)])
    psi = 15.*(a*a - 1 - 2*np.log(a) + np.log(a)**2)
    for key, reference in {"F": stretch, "PK1": piola, "S": piola @ stretch.T / a,
                           "SENER": psi, "STATE_DAMAGE": 1., "STATE_DISSIPATED_ENERGY": .05}.items():
        value = result.field(key)
        np.testing.assert_allclose(value, np.broadcast_to(reference, value.shape), atol=1.e-12, rtol=1.e-12)
    coords = step.state.u.function_space.tabulate_dof_coordinates()
    np.testing.assert_allclose(result.field("RF")[coords[:, 0] < .01, 0].sum(), -piola[0, 0], atol=1.e-12)


def test_finite_public_trial_rejection_does_not_commit_damage():
    step = _stretch("hexahedron", 2.)
    step.run(until_step=9)
    accepted = step.residual.snapshot()
    with pytest.raises(ValueError, match="Rejected window"):
        step.run(until_step=16)
    assert step.residual.snapshot()["output_hash"] == accepted["output_hash"]


def test_rebuild_across_accepted_windows_matches_global_search_and_restart(tmp_path):
    ref = _impact([120.], friction=.25)
    ref.run()
    def make():
        return _impact([120.], bound=.004, friction=.25, refresh=True)

    step = make()
    step.run(until_step=61)
    assert step.residual.body.storage.stats["contact_rebuilds"] >= 1
    path = step.save_checkpoint(tmp_path / "adaptive")
    resumed = make()
    resumed.load_checkpoint(path)
    step.run()
    resumed.run()
    _match(step, resumed)
    for key, value in ref.residual.latest.items():
        np.testing.assert_allclose(step.residual.latest[key], value, rtol=1.e-12, atol=2.e-13)
    # A search may refresh between windows, never during an uncovered sweep.
    short = _impact([120.], bound=.001, refresh=True)
    with pytest.raises(ValueError, match="Rejected window"):
        short.run()
    assert short.completed_steps == 0


def test_adaptive_restart_requires_the_same_search_clock(tmp_path):
    def make(window):
        return _impact([120.], bound=.0025, refresh=True, window=window)

    source = make(17)
    source.run(until_step=17)
    path = source.save_checkpoint(tmp_path / "adaptive-clock")
    target = make(16)
    target.run(until_step=5)
    prior = target.residual.snapshot()
    with pytest.raises(ValueError, match="Incompatible"):
        target.load_checkpoint(path)
    assert target.completed_steps == 5
    assert target.residual.snapshot()["checksum"] == prior["checksum"]
    resumed = make(17)
    resumed.load_checkpoint(path)
    for step in (source, target, resumed):
        step.run(until_step=32)
    _match(resumed, source)
    np.testing.assert_allclose(target.residual.latest["u"], source.residual.latest["u"])

    # Without adaptive search, window size remains an execution choice.
    original = _step()
    original.run(until_step=5)
    other = _step(execution_kernel=time.ResidentExecution(window=4))
    other.load_checkpoint(original.save_checkpoint(tmp_path / "fixed"))
    other.run()
    original.run()
    _match(other, original)


@pytest.fixture
def simulated_device(monkeypatch):
    from types import SimpleNamespace
    from agentfem import dependencies
    device = SimpleNamespace(current_device=lambda: 0)
    monkeypatch.setattr(dependencies, "cuda_torch", lambda name: SimpleNamespace(cuda=device))
    return device


def test_advice_matches_scheduled_io_and_runtime_observations(tmp_path, simulated_device):

    def inspect(device, interval, folder, **changes):
        model, u = _cube()
        checkpoint = checkpointing.every(interval, directory=tmp_path / folder, **changes)
        options = _options(device=device) | dict(checkpoint=checkpoint)
        return step_providers.step_capability(model, target=u, options=options)

    cpu = inspect("cpu", 6, "host")
    same = inspect("cuda", 6, "device")
    assert cpu["execution"]["workload"] == same["execution"]["workload"]
    for other in (inspect("cuda", 23, "device"), inspect("cuda", 6, "device", final=False),
                  inspect("cuda", 6, "device", keep_last=1)):
        with pytest.raises(ValueError, match="same physics"):
            time.recommend_resident(cpu, other)

    def observed(**options):
        return _step().solve_result(**options).metadata["resident_execution"]["workload"]

    plain = observed()
    written = observed(output=tmp_path / "first.xdmf")
    assert written == observed(output=tmp_path / "second.xdmf")
    assert len({plain, written, observed(progress=lambda *_: None)}) == 3


def test_resume_timings_cannot_stand_in_for_full_job_samples(tmp_path):
    full = _step().solve_result().metadata["resident_execution"]
    split = _step()
    split.run(until_step=19)
    cold = _step()
    cold.load_checkpoint(split.save_checkpoint(tmp_path / "nineteen"))
    for job in (split, cold):
        suffix = job.solve_result().metadata["resident_execution"]
        assert suffix["completed"] == full["completed"] == 23
        assert suffix["workload"] != full["workload"]
    _match(split, cold)


def test_device_advice_requires_local_complete_and_verified_evidence(monkeypatch, simulated_device):
    model, u = _cube()
    cpu = step_providers.step_capability(model, target=u, options=_options())
    gpu = step_providers.step_capability(model, target=u, options=_options(device="cuda", capture=True))
    assert cpu["ready"] and gpu["ready"] and not model.steps
    suggest = time.recommend_resident
    assert suggest(cpu, gpu)["device"] == "cpu"
    assert suggest(cpu, {"ready": False})["reason"] == "cuda_unavailable"
    assert suggest(cpu, gpu, free_bytes=1)["reason"] == "state_exceeds_memory"
    other = step_providers.step_capability(model, target=u, options=_options(window=3, device="cuda"))
    with pytest.raises(ValueError, match="same physics"):
        suggest(cpu, other)
    references = [_step().solve_result().metadata["resident_execution"] for _ in range(3)]
    assert all(r["workload"] == gpu["execution"]["workload"] for r in references)
    # Policy logic only. A synthetic timing must not become hardware evidence.
    actual = gpu["execution"] | dict(executed_device="cuda", completed=23,
                                    measurements={"graph_replays": 12})
    data = [dict(execution=item, wall_ms=cost+i, verified=True, peak_bytes=8192)
            for i, ref in enumerate(references) for item, cost in (
                (ref, 10.), (actual | dict(trial_id=str(i)), 4.))]
    advise = lambda: suggest(cpu, gpu, measurements=data, free_bytes=8192)
    assert suggest(cpu, gpu, measurements=data)["device"] == "cpu"
    assert advise()["device"] == "cuda"
    import json
    copied = json.loads(json.dumps(data[:2]*3))
    assert suggest(cpu, gpu, measurements=copied, free_bytes=8192)["device"] == "cpu"
    for change in (dict(trial_id=None), dict(timing_session="elsewhere"), dict(cuda_index=1),
                   dict(measurements={"graph_replays": 0})):
        modified = data[:-1] + [dict(data[-1], execution=data[-1]["execution"] | change)]
        assert suggest(cpu, gpu, measurements=modified, free_bytes=8192)["device"] == "cpu"
    simulated_device.current_device = lambda: 1
    assert advise()["reason"] == "cuda_device_changed"
    other = step_providers.step_capability(model, target=u, options=_options(device="cuda", capture=True))
    assert suggest(cpu, other, measurements=data, free_bytes=8192)["device"] == "cpu"
    simulated_device.current_device = lambda: 0
    with monkeypatch.context() as changed:
        changed.setenv("OMP_NUM_THREADS", "1234")
        assert advise()["reason"] == "different_timing_session"
    data[-1]["wall_ms"] = 10.
    assert advise()["reason"] == "cpu_faster_or_overlapping"
    data[-1]["verified"] = False
    assert advise()["reason"] == "insufficient_local_measurements"
    data[-1]["verified"] = True
    data[-1]["execution"] = actual | dict(completed=17)
    assert advise()["reason"] == "insufficient_local_measurements"
