# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from threading import Event, get_ident
import numpy as np
import pytest
from agentfem.mechanics._deformable_contact_explicit import DeformableQ1ContactResidual


@pytest.mark.parametrize('body_failure,geometry_failure', [(False,False),(True,False),(False,True),(True,True)])
def test_owner_thread_join_and_failure_precedence(body_failure, geometry_failure):
    contact = object.__new__(DeformableQ1ContactResidual)
    owner = get_ident()
    from agentfem.diagnostics import PerformanceLedger
    class OwnerLedger(PerformanceLedger):
        def add(self, name, elapsed):
            assert get_ident() == owner
            super().add(name, elapsed)
    contact.performance = OwnerLedger()
    started, body_started, finished = Event(), Event(), Event()
    calls = []
    vector = SimpleNamespace(destroy=lambda: calls.append('destroy'))
    contact._values = lambda: (np.zeros((2,3)), np.zeros((3,3)))
    def geometry(values):
        assert get_ident() != owner
        assert all(not v.flags.writeable for v in values)
        started.set()
        assert body_started.wait(2)
        finished.set()
        if geometry_failure: raise ValueError('geometry')
        return 'response'
    def body():
        assert get_ident() == owner
        assert started.wait(2)
        body_started.set()
        if body_failure: raise ValueError('body')
        return vector
    def rollback():
        assert get_ident() == owner and finished.is_set()
        contact.trial = None
        calls.append('rollback')
    contact.base = SimpleNamespace(assemble_vector=body)
    contact._evaluate_contact = geometry
    contact.rollback = rollback
    contact._add = lambda v,r: calls.append(('add',get_ident(),r))
    with contact.overlap_execution():
        with pytest.raises(RuntimeError, match='already active'):
            with contact.overlap_execution(): pass
        if body_failure or geometry_failure:
            with pytest.raises(ValueError, match='geometry' if geometry_failure else 'body'):
                contact.assemble_vector()
            assert contact.trial is None
            assert ('destroy' in calls) == (not body_failure)
        else:
            assert contact.assemble_vector() is vector
            assert calls == [('add',owner,'response')]
        assert not contact._geometry_busy
    assert contact._geometry_executor is None
    assert contact.performance.counts['deformable_contact_inclusive'] == 1
    assert contact.performance.counts['contact_owner_wait'] == 1
    assert contact.performance.seconds['deformable_contact_inclusive'] >= 0


def test_real_contact_same_path_and_restart(tmp_path):
    from test_deformable_contact_explicit import make_step
    serial, overlap = make_step(), make_step()
    serial.run()
    with overlap.residual.overlap_execution(): overlap.run(until_step=7)
    checkpoint = overlap.save_checkpoint(tmp_path/'partial')
    resumed = make_step()
    resumed.load_checkpoint(checkpoint)
    with resumed.residual.overlap_execution(): resumed.run()
    np.testing.assert_array_equal(serial.state.u.value.x.array, resumed.state.u.value.x.array)
    assert serial.history_records == resumed.history_records


@pytest.mark.parametrize("cylinder", [False, True])
def test_rigid_trials_use_detached_geometry_and_resume_in_order(tmp_path, monkeypatch, cylinder):
    from agentfem.boundary_models import dolfinx_explicit_contact as tools
    from test_response_material_step import contact_step

    serial = contact_step(cylinder=cylinder)
    serial.run()
    first = contact_step(cylinder=cylinder)
    second = contact_step(cylinder=cylinder)
    original = tools._project_tool
    owner = get_ident()
    calls = []

    def detached(trace, *args):
        assert get_ident() != owner and not trace.query_points.flags.writeable
        calls.append(trace.number_of_nodes)
        return original(trace, *args)

    monkeypatch.setattr(tools, "_project_tool", detached)
    with tools._overlap_rigid_tools(first.residual, first.material_residual):
        first.run(until_step=2)
    assert first.residual._tool_executor is None
    second.load_checkpoint(first.save_checkpoint(tmp_path / "rigid"))
    with tools._overlap_rigid_tools(second.residual, second.material_residual):
        second.run()
    assert len(calls) == 8
    assert second.history_records == serial.history_records
    assert second.residual.snapshot() == serial.residual.snapshot()
    for name in ("u", "v", "a"):
        np.testing.assert_array_equal(getattr(second.state, name).value.x.array,
                                      getattr(serial.state, name).value.x.array)


@pytest.mark.parametrize("body_fails", [False, True])
def test_rigid_overlap_joins_failure_and_preserves_accepted_state(monkeypatch, body_fails):
    from agentfem.boundary_models import dolfinx_explicit_contact as tools
    from test_response_material_step import contact_step

    step = contact_step()
    step.run(until_step=1)
    before = step.residual.snapshot()
    started, finish, finished = Event(), Event(), Event()
    assemble = step.material_residual.assemble_vector

    def fail_tool(*args):
        started.set()
        assert finish.wait(3)
        finished.set()
        raise ValueError("tool failed")

    def body():
        assert started.wait(3)
        finish.set()
        if body_fails:
            raise ValueError("body failed")
        return assemble()

    with monkeypatch.context() as local:
        local.setattr(tools, "_project_tool", fail_tool)
        local.setattr(step.material_residual, "assemble_vector", body)
        with tools._overlap_rigid_tools(step.residual, step.material_residual):
            with pytest.raises(ValueError, match="body failed" if body_fails else "tool failed"):
                step.run(until_step=2)
            assert finished.is_set()
            assert step.residual.snapshot() == before
            assert step.completed_steps == 1
    step.run()
    reference = contact_step()
    reference.run()
    assert step.history_records == reference.history_records


def test_tool_law_failure_does_not_reject_a_valid_projection(monkeypatch):
    from agentfem.boundary_models import dolfinx_explicit_contact as tools
    from test_response_material_step import contact_step

    step = contact_step()
    step.run(until_step=1)
    before = step.residual.snapshot()
    lifecycle = step.residual.lifecycle
    projected = lifecycle.successful_projections
    rejected = lifecycle.rejected_projections

    evaluate = tools.FrictionlessPenaltyContactLaw.evaluate

    def reject(law, *args):
        if law is step.residual.law:
            raise ValueError("law failed")
        return evaluate(law, *args)

    with monkeypatch.context() as local:
        local.setattr(tools.FrictionlessPenaltyContactLaw, "evaluate", reject)
        with tools._overlap_rigid_tools(step.residual, step.material_residual):
            with pytest.raises(ValueError, match="law failed"):
                step.run(until_step=2)
    assert lifecycle.successful_projections == projected + 1
    assert lifecycle.rejected_projections == rejected
    assert step.residual.snapshot() == before
    step.run()
    reference = contact_step()
    reference.run()
    assert step.history_records == reference.history_records


def test_step_rejects_overlap_without_deformable_pair():
    from test_response_material_step import make_step
    with pytest.raises(ValueError, match='requires a deformable'):
        make_step(contact_execution='overlap')
    with pytest.raises(ValueError, match='serial or overlap'):
        make_step(contact_execution='anything')


def test_public_step_scopes_worker_and_result(tmp_path):
    from test_response_deformable_step import make_step
    serial = make_step()
    serial.run()
    partial = make_step(contact_execution='overlap')
    partial.run(until_step=2)
    assert partial.deformable_residual._geometry_executor is None
    saved = partial.save_checkpoint(tmp_path/'public')
    resumed = make_step(contact_execution='overlap')
    resumed.load_checkpoint(saved)
    assert resumed.solve_result() is not None
    assert resumed.deformable_residual._geometry_executor is None
    assert resumed.summary()['contact_execution'] == 'overlap'
    np.testing.assert_array_equal(serial.state.u.value.x.array, resumed.state.u.value.x.array)
    assert serial.history_records == resumed.history_records
