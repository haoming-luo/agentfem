# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Named accepted-motion probes reuse the finite-element station stencil."""

import numpy as np
import pytest
from dolfinx import geometry
from mpi4py import MPI

from agentfem import fields, mesh, results, state, units
from test_transient_restart import _dynamic_step, _heat_step


@pytest.mark.parametrize("implicit", [False, True])
def test_named_motion_probes_bind_once_and_keep_station_evidence(implicit, monkeypatch):
    step = _dynamic_step(implicit=implicit, unit_system=units.si())
    requests = (
        results.probe_history("uy", field="U", at=(.75, .1), component=1, unit="m",
                              description="Vertical displacement."),
        results.probe_history("vx", field="V", at=(.8, .1), component=0, unit="m/s"),
        results.probe_history("ax", field="A", at=(.9, .1), component=0, unit="m/s^2"),
    )
    built = []
    create = geometry.bb_tree

    def count(*args, **kwargs):
        built.append(1)
        return create(*args, **kwargs)

    monkeypatch.setattr(geometry, "bb_tree", count)
    result = step.solve_result(history=requests)
    assert len(built) == len(requests)
    assert all(isinstance(request, results.DynamicHistoryRequest) for request in requests)
    assert callable(results.dynamic_history)
    assert result.histories["uy"].description == "Vertical displacement."
    meta = result.metadata["transient"]
    assert meta["history_requests"] == [r.summary() for r in requests]
    for request, value in zip(requests, (step.state.u, step.state.v, step.state.a)):
        trace = result.histories[request.name]
        assert trace.unit == request.unit
        np.testing.assert_allclose(trace.abscissa, np.arange(step.steps + 1) * step.dt)
        expected = results.probe(value, at=request.at)[request.component]
        assert trace.values[-1] == pytest.approx(expected, rel=1.e-10, abs=1.e-18)
        assert np.max(np.abs(trace.values)) > 0
        station = meta["sampling_evidence"][request.name]
        np.testing.assert_allclose(station["coordinates"][:2], request.at)
        assert sum(station["weights"]) == pytest.approx(1.)


@pytest.mark.parametrize("change", [
    {"field": "T"}, {"component": -1}, {"component": None}, {"component": True},
    {"component": 2}, {"component": 1.5}, {"at": [[.3, .1]]},
    {"name": " "}, {"name": "time"},
])
def test_motion_probe_rejects_ambiguous_channels(change):
    options = dict(name="uy", field="U", component=1, at=(.3, .1))
    with pytest.raises(ValueError):
        results.probe_history(**{**options, **change})


@pytest.mark.parametrize("kind, options, reason", [
    ("heat", {}, "step.state"),
    ("motion", {"at": (.3, .1, 0.)}, "dimension"),
    ("motion", {"unit": "mm"}, "conflicts with model units"),
])
def test_motion_probe_fails_before_advancing(kind, options, reason):
    step = _heat_step() if kind == "heat" else _dynamic_step(implicit=False, unit_system=units.si())
    probe = results.probe_history("uy", field="U", component=1, **{"at": (.3, .1), **options})
    with pytest.raises(ValueError, match=reason):
        step.run(history=(probe,))
    assert step.completed_steps == 0 and not step.history_records


def test_snapshot_output_does_not_accept_a_live_motion_channel(tmp_path):
    probe = results.probe_history("uy", field="U", at=(.3, .1), component=1)
    with pytest.raises(ValueError, match="transient step"):
        results.output_plan(tmp_path, requests=(probe,))


@pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="serial temporary checkpoint")
@pytest.mark.parametrize("implicit", [False, True])
def test_same_name_requires_same_field_component_and_station_on_restart(implicit, tmp_path):
    def probe(*, field="U", component=1, at=(.75, .1), note=""):
        return results.probe_history("monitor", field=field, at=at,
                                     component=component, description=note)

    original = _dynamic_step(implicit=implicit)
    original.run(history=(probe(),), until_step=1)
    saved = original.save_checkpoint(tmp_path / "paused")
    step = _dynamic_step(implicit=implicit)
    step.load_checkpoint(saved)
    for changed in (probe(field="V"), probe(component=0), probe(at=(.8, .1))):
        with pytest.raises(RuntimeError, match="checkpoint history 'monitor'"):
            step.solve_result(history=(changed,))
        assert step.completed_steps == 1
    # A new caption does not change the measurement.
    solution = step.solve_result(history=(probe(note="Tip travel"),))
    expected = _dynamic_step(implicit=implicit).solve_result(history=(probe(),))
    np.testing.assert_allclose(solution.histories["monitor"].values,
                               expected.histories["monitor"].values, rtol=1.e-10, atol=1.e-18)


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="requires MPI")
def test_motion_probe_rejects_inconsistent_channels_and_nonfinite_owner_on_all_ranks():
    from types import SimpleNamespace

    comm = MPI.COMM_WORLD
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 4), comm=comm)
    step = SimpleNamespace(state=state.second_order_state(fields.displacement(domain)))
    point = (.2, .3)
    inconsistent = results.probe_history("v", at=point, field="V", component=int(comm.rank > 0))
    with pytest.raises(RuntimeError, match="differs across MPI ranks"):
        inconsistent.validate_transient(step)
    probe = results.probe_history("vy", at=point, field="V", component=1)
    probe.validate_transient(step)
    assert probe.evaluate_transient(step, 0.) == 0.
    if comm.rank == probe._sampling["owner_rank"]:
        step.state.v.x.array.fill(np.nan)
    with pytest.raises(ValueError, match="NONFINITE"):
        probe.evaluate_transient(step, 1.)
    if comm.rank == 0:
        step.state.v = None
    with pytest.raises(ValueError, match="dimension"):
        probe.validate_transient(step)
