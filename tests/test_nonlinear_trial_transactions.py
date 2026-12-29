# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary nonlinear increments: only publish a complete accepted station."""

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import constraints, problems, solvers, steps


class _Stations:
    requires_field_snapshot = False

    def __init__(self):
        self.samples = []

    def snapshot_runtime_state(self):
        return self.samples.copy()

    def restore_runtime_state(self, samples):
        self.samples[:] = samples

    def checkpoint_state(self):
        return self.samples.copy()

    def restore_checkpoint_state(self, samples, *, current_snapshot):
        assert samples[-1] == current_snapshot.load_factor
        self.samples[:] = samples

    def reset(self, initial):
        self.samples[:] = [initial.load_factor]

    def prepare_resume(self, initial):
        assert self.samples[-1] == initial.load_factor

    def accept(self, station):
        self.samples.append(station.load_factor)


def _problem(*, output_every=1):
    domain = mesh.create_unit_interval(MPI.COMM_WORLD, 4)
    u = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    factor = fem.Constant(domain, 0.)
    prescribed = fem.Constant(domain, 0.)
    path = problems.incremental_nonlinear(
        None, u, factor=factor,
        value_path=constraints.PrescribedValuePath(constants=((prescribed, 2.),)),
        incrementation=steps.automatic(initial=.25, minimum=.0625, maximum=.5, cutback_factor=.5),
        output_every=output_every, progress=False,
    )

    def solve():
        # Depend on both the accepted field and the live load.
        u.x.array[:] += float(factor.value)
        return u, solvers.NonlinearSolveInfo(2, 1, 0.)

    path._attempt_solver = solve
    path.accepted_observers = (_Stations(),)
    return path


@pytest.mark.parametrize(
    "stage", ["load", "check", "invalid", "interrupt", "unsupported", "report", "checkpoint"],
)
def test_mid_trial_failure_rolls_back_and_resumes_without_cutback(stage):
    step = _problem()
    reference = _problem()
    reference.solve()
    fault = {"interrupt": KeyboardInterrupt, "unsupported": NotImplementedError}
    error = fault.get(stage, RuntimeError)("trial")
    solve = step._attempt_solver
    loads = []

    def load(value):
        loads.append(value)
        if stage == "load" and value > .25:
            raise error

    def attempt():
        result = solve()
        if stage in fault and float(step.factor.value) > .25:
            raise error
        return result

    def check():
        if float(step.factor.value) > .25:
            if stage == "check":
                raise error
            if stage == "invalid":
                return None
        return {}

    def progress(event):
        if stage == "report" and event.kind == "increment_converged" and event.increment == 2:
            raise error

    def checkpoint():
        if stage == "checkpoint" and len(step.accepted_increments) == 2:
            step.checkpoints.append("provisional")
            raise error

    step.update_load, step.acceptance_check, step.progress = load, check, progress
    step._attempt_solver = attempt
    step._save_scheduled_checkpoint = checkpoint
    with pytest.raises(TypeError if stage == "invalid" else type(error)) as caught:
        step.solve()
    if stage != "invalid":
        assert caught.value is error
    assert step.accepted_load_factor == float(step.factor.value) == loads[-1] == .25
    assert float(step.value_path.constants[0][0].value) == .5
    assert step.accepted_increments == step.attempted_increments == reference.accepted_increments[:1]
    assert step.next_increment_size == reference.accepted_increments[1].load_factor - .25
    assert [s.load_factor for s in step.snapshots] == [0., .25]
    assert step.accepted_observers[0].samples == [0., .25]
    assert not step.checkpoints
    assert not any(e.increment == 2 for e in step.execution_events)
    np.testing.assert_array_equal(step.solution.x.array, .25)
    step.update_load, step.acceptance_check, step.progress = None, None, False
    step._attempt_solver = solve
    del step._save_scheduled_checkpoint
    step.solve()
    assert step.last_solve_info == reference.last_solve_info
    assert step.accepted_observers[0].samples == reference.accepted_observers[0].samples
    np.testing.assert_array_equal(step.solution.x.array, reference.solution.x.array)


def test_cleanup_error_does_not_mask_original_interruption():
    step = _problem()
    failure = KeyboardInterrupt("during acceptance")

    def check():
        if float(step.factor.value) > .25:
            raise failure
        return {}

    def load(value):
        if value == .25 and step.accepted_load_factor == .25:
            raise RuntimeError("cannot restore external loading")

    step.update_load, step.acceptance_check = load, check
    with pytest.raises(KeyboardInterrupt) as caught:
        step.solve()
    assert caught.value is failure
    assert any("cannot restore external loading" in note for note in failure.__notes__)
    assert step.accepted_load_factor == float(step.factor.value) == .25
    np.testing.assert_array_equal(step.solution.x.array, .25)


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires a peer")
@pytest.mark.parametrize("stage", ["load", "check", "report", "checkpoint"])
def test_single_rank_callback_failure_is_collective(stage):
    step = _problem()
    error = ValueError("rank-local failure")
    local = MPI.COMM_WORLD.rank == 1

    def fail(at, factor):
        if local and at == stage and factor > .25:
            raise error
        return {}

    step.update_load = lambda value: fail("load", value)
    step.acceptance_check = lambda: fail("check", float(step.factor.value))
    step.progress = lambda event: fail("report", step.accepted_load_factor)
    step._save_scheduled_checkpoint = lambda: fail("checkpoint", step.accepted_load_factor)
    with pytest.raises(ValueError if local else RuntimeError, match="rank-local failure") as caught:
        step.solve()
    if local:
        assert caught.value is error
    assert step.accepted_load_factor == float(step.factor.value) == .25
    assert step.accepted_observers[0].samples == [0., .25]
    np.testing.assert_array_equal(step.solution.x.array, .25)
    step.update_load, step.acceptance_check, step.progress = None, None, False
    del step._save_scheduled_checkpoint
    step.solve()
    reference = _problem()
    reference.solve()
    assert step.last_solve_info == reference.last_solve_info


def _first_owner(step):
    # A tiny mesh can leave rank zero with no owned or ghost rows.
    comm = step.solution.function_space.mesh.comm
    owned = step.solution.function_space.dofmap.index_map.size_local
    source = np.array(comm.rank if owned else comm.size, dtype=np.int32)
    comm.Allreduce(MPI.IN_PLACE, source, op=MPI.MIN)
    return int(source)


def test_continuation_rejects_a_changed_local_field_on_all_ranks():
    step = _problem()
    step.solve(until=.25)
    owner = _first_owner(step)
    if MPI.COMM_WORLD.rank == owner:
        step.solution.x.array[0] += .01
    with pytest.raises(RuntimeError, match=f"Rank {owner}: .*last accepted state"):
        step.solve()
    assert step.accepted_load_factor == .25
    np.testing.assert_array_equal(step.accepted_observers[0].samples, [0., .25])
    step.solution.x.array[:] = .25
    step.solve()
    assert step.accepted_load_factor == 1.


@pytest.mark.parametrize("stage", ["check", "observer", "report"])
def test_callbacks_cannot_change_the_equilibrium_even_on_the_final_increment(stage):
    step = _problem()
    owner = _first_owner(step)
    observer = step.accepted_observers[0]
    accept = observer.accept

    def mutate(at):
        if stage == at and float(step.factor.value) == 1. and MPI.COMM_WORLD.rank == owner:
            u = step.solution.x.array
            u[0] = np.nextafter(u[0], np.inf)
        return {}

    def observe(station):
        accept(station)
        mutate("observer")

    step.acceptance_check, observer.accept = lambda: mutate("check"), observe
    step.progress = lambda event: mutate("report") if event.kind == "increment_converged" else None
    with pytest.raises(RuntimeError, match="changed the converged"):
        step.solve()
    assert step.accepted_load_factor == float(step.factor.value) == observer.samples[-1] < 1.
    assert step.accepted_increments == step.attempted_increments
    assert [s.load_factor for s in step.snapshots] == observer.samples
    np.testing.assert_array_equal(step.solution.x.array, step.snapshots[-1].solution.x.array)
    step.acceptance_check, observer.accept, step.progress = None, accept, False
    step.solve()
    reference = _problem()
    reference.solve()
    assert step.last_solve_info == reference.last_solve_info
    np.testing.assert_array_equal(step.solution.x.array, reference.solution.x.array)


@pytest.mark.parametrize("stage", ["equilibrium", "physical", "observer"])
def test_rejected_attempt_is_recorded_and_cut_back_on_all_ranks(stage):
    step = _problem()
    observer = step.accepted_observers[0]
    solve, accept = step._attempt_solver, observer.accept
    source = _first_owner(step)

    def reject(at):
        return at == stage and not step.attempted_increments and MPI.COMM_WORLD.rank == source

    def attempt():
        u, info = solve()
        if reject("equilibrium"):
            u.x.array[:] = np.nan
        return u, info

    def observe(station):
        accept(station)
        if reject("observer"):
            raise ValueError("invalid evidence")

    step._attempt_solver, observer.accept = attempt, observe
    step.acceptance_check = lambda: {"accepted": not reject("physical")}
    step.solve()
    assert not step.attempted_increments[0].converged
    assert step.attempted_increments[1:] == step.accepted_increments
    accepted = [item.load_factor for item in step.accepted_increments]
    assert accepted[0] == .125
    assert observer.samples == [0., *accepted]
    assert [s.load_factor for s in step.snapshots] == observer.samples
    np.testing.assert_array_equal(step.solution.x.array, sum(accepted))


@pytest.mark.parametrize("prior", [0, 1])
def test_interrupted_cutback_keeps_the_pending_attempt_and_budget(prior):
    def build(interrupt):
        step = _problem()

        def check():
            nonlocal interrupt
            if len(step.attempted_increments) == prior:
                return {"accepted": False}
            if interrupt and len(step.attempted_increments) == prior + 1:
                interrupt = False
                raise ValueError("interrupted retry")
            return {}

        step.acceptance_check = check
        return step

    step, reference = build(True), build(False)
    loads = []
    step.update_load = loads.append
    reference.solve()
    with pytest.raises(ValueError, match="interrupted retry"):
        step.solve()
    assert step.attempted_increments == reference.attempted_increments[:prior + 1]
    loads.clear()
    step.solve()
    assert loads[1] == reference.accepted_increments[prior].load_factor
    assert step.last_solve_info == reference.last_solve_info
    np.testing.assert_array_equal(step.solution.x.array, reference.solution.x.array)


def _checkpoint_problem():
    step = _problem()
    step.accepted_history_recorders["stations"] = step.accepted_observers[0]
    return step


@pytest.mark.parametrize("prior", [0, 1])
def test_interrupted_retry_cannot_overwrite_a_good_checkpoint(tmp_path, prior):
    folder = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    good = _checkpoint_problem()
    good.solve(until=.25)
    path = good.save_checkpoint(folder / "resume")
    before = path.read_bytes(), set(folder.iterdir())
    step = good if prior else _checkpoint_problem()

    def reject_then_interrupt():
        if len(step.attempted_increments) == prior:
            return {"accepted": False}
        raise ValueError("interrupted retry")

    step.acceptance_check = reject_then_interrupt
    with pytest.raises(ValueError, match="interrupted retry"):
        step.solve()
    pending = step.attempted_increments.copy(), step.next_increment_size
    with pytest.raises(ValueError, match="checkpoint .*histor"):
        step.save_checkpoint(path)
    assert (step.attempted_increments, step.next_increment_size) == pending
    assert (path.read_bytes(), set(folder.iterdir())) == before
    restarted = _checkpoint_problem()
    restarted.load_checkpoint(path)
    assert restarted.accepted_load_factor == .25


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires a peer")
def test_checkpoint_recorder_mismatch_stops_before_callback_collectives(tmp_path):
    folder = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    step = _checkpoint_problem()
    step.solve(until=.25)
    path = step.save_checkpoint(folder / "resume")
    if MPI.COMM_WORLD.rank == 1:
        step.accepted_history_recorders["changed"] = step.accepted_history_recorders.pop("stations")
    for operation in (step.load_checkpoint, step.save_checkpoint):
        with pytest.raises(ValueError, match="identity differs across ranks"):
            operation(path)


@pytest.mark.parametrize(
    "stage", ["checkpoint_state", "snapshot_runtime_state", "restore_checkpoint_state", "_update_factor"],
)
def test_checkpoint_recorder_failure_is_atomic_on_all_ranks(tmp_path, stage, monkeypatch):
    folder = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    step = _checkpoint_problem()
    step.solve(until=.25)
    path = step.save_checkpoint(folder / "resume")
    before = path.read_bytes(), set(folder.iterdir())
    step.solve()
    values = step.solution.x.array.copy()
    recorder = step.accepted_observers[0]
    samples = recorder.samples.copy()
    target = step if stage == "_update_factor" else recorder
    original = getattr(target, stage)
    local = MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size - 1
    error = KeyboardInterrupt("recorder interrupted")

    def interrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        if local and (stage != "_update_factor" or args[0] == .25):
            raise error
        return result

    with monkeypatch.context() as patch:
        patch.setattr(target, stage, interrupt)
        operation = step.save_checkpoint if stage == "checkpoint_state" else step.load_checkpoint
        with pytest.raises(KeyboardInterrupt if local else RuntimeError, match="recorder interrupted"):
            operation(path)
    assert (path.read_bytes(), set(folder.iterdir())) == before
    assert step.accepted_load_factor == float(step.factor.value) == 1.
    assert samples == recorder.samples
    np.testing.assert_array_equal(step.solution.x.array, values)
    step.load_checkpoint(path)
    assert step.accepted_load_factor == recorder.samples[-1] == .25


@pytest.mark.parametrize("needs_fields", [False, True])
def test_only_copy_fields_when_saving_or_requested(needs_fields):
    step = _problem(output_every=2)
    observer = step.accepted_observers[0]
    observer.requires_field_snapshot = needs_fields
    copies = []

    def snapshot():
        copies.append(float(step.factor.value))
        return step.solution, {}

    step.snapshot_field_factory = snapshot
    step.solve()
    saved = [s.load_factor for s in step.snapshots]
    assert len(saved) < len(observer.samples)
    assert copies == (observer.samples if needs_fields else saved)
