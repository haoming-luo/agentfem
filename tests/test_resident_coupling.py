# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Coupled finite-strain, friction and graph-transaction controls."""

import numpy as np
import pytest

from agentfem import constitutive as laws
from agentfem.mechanics._resident_solid import ResidentSolid
from validation.portability.verify_resident_finite import qualify


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_directional_failure_sliding_reversal_checkpoint_and_retry(device):
    if device != "cpu":
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("Optional NVIDIA hardware")
    report = qualify(device, windows=11)
    assert all(r["retry_exact"] and r["restart_exact"] for r in report.values())


@pytest.mark.parametrize("device", ["cpu", "torch-cpu"])
def test_sliding_projects_each_endpoint_once_and_seeds_each_window(device, monkeypatch):
    from agentfem.boundary_models._resident_contact import _Pair
    from validation.portability.verify_resident_finite import motions, specimen

    if device != "cpu":
        pytest.importorskip("torch")
    body, nodes = specimen(device)
    baseline, _ = specimen(device)
    motion = motions(nodes, 40, 0)[0]
    # Re-project each end independently as a one-step trajectory.
    rows = [baseline.advance(.0001, 1, motion=row[None], record_contact=True) for row in motion]
    calls = []
    project = _Pair._closest

    def counted(pair, positions):
        calls.append(id(pair))
        return project(pair, positions)

    monkeypatch.setattr(_Pair, "_closest", counted)
    for start, stop in ((0, 21), (21, 22), (22, 40)):
        calls.clear()
        result = body.advance(.0001, stop-start, motion=motion[start:stop], record_contact=True)
        for pair in body.contact.pairs:
            assert calls.count(id(pair)) == stop-start+1
        for key, value in result.items():
            expected = (np.concatenate([row[key] for row in rows[start:stop]])
                        if key.endswith("_history") else rows[stop-1][key])
            np.testing.assert_array_equal(value, expected, err_msg=key)


def _body(width, device):
    points = np.indices((2, 2, 2))[::-1].reshape(3, 8).T.astype(float)
    if width == 4:
        points = points[[0, 1, 2, 4]]
    law = laws.neo_hookean(young=1., poisson=.25, density=1.)
    body = ResidentSolid(points, np.arange(width)[None], np.zeros_like(points),
                         law=law, density=1., constrained=np.arange(points.size), device=device)
    return body, points


@pytest.mark.parametrize("device", ["cpu", "torch-cpu"])
@pytest.mark.parametrize("width", [4, 8])
def test_rigid_rotation_and_virtual_work(width, device):
    if device != "cpu":
        pytest.importorskip("torch")
    body, xyz = _body(width, device)

    def impose(u):
        motion = np.zeros((1, xyz.size, 3))
        motion[0, :, 0] = u.ravel()
        values = body.advance(.001, 1, motion=motion)
        energy = values["stored_energy"].mean() / (6 if width == 4 else 1)
        return energy, values["residual"]

    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    energy, force = impose(xyz @ rot.T + 5. - xyz)
    assert abs(energy) < 1.e-14
    np.testing.assert_allclose(force, 0., atol=1.e-13)
    rng = np.random.default_rng(428)
    u = xyz @ rot.T - xyz + .03*rng.normal(size=xyz.shape)
    v = rng.normal(size=u.shape)
    h = 1.e-6
    derivative = (impose(u+h*v)[0] - impose(u-h*v)[0]) / (2*h)
    _, force = impose(u)
    np.testing.assert_allclose(derivative, (force*v).sum(), rtol=1.e-8, atol=2.e-10)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-13)
    np.testing.assert_allclose(np.cross(u+xyz, force).sum(axis=0), 0., atol=1.e-13)


def test_hex_corner_inversion_is_invisible_at_all_eight_gauss_points():
    body, xyz = _body(8, "cpu")
    u = np.zeros_like(xyz)
    u[7] = -.35
    f, ok = body.kinematics(u)
    assert not ok and np.linalg.det(f).min() > .3
    # At (1,1,1), J = 1 - 3*0.35 < 0.
    state = body.snapshot()
    motion = np.zeros((1, xyz.size, 3))
    motion[0, :, 0] = u.ravel()
    with pytest.raises(ValueError, match="Rejected"):
        body.advance(.001, 1, motion=motion)
    assert body.snapshot()["checksum"] == state["checksum"]


@pytest.fixture
def graph_protocol(monkeypatch):
    # A CPU protocol double exercises cache ownership, not CUDA correctness.
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from agentfem.time import _cuda_step

    def capture(xp, state, increment, count, observe):
        view = None

        def replay():
            nonlocal view
            values, output = increment(state)
            for dest, value in zip(state, values, strict=True):
                dest.copy_(value)
            if view is None:
                view = tuple(torch.empty_like(value) for value in output)
            for dest, value in zip(view, output, strict=True):
                dest.copy_(value)

        for i in range(count):
            replay()
            observe(i, view)
        return SimpleNamespace(replay=replay), view

    monkeypatch.setattr(_cuda_step, "_capture", capture)
    return torch


def test_graph_cache_owns_two_addresses_refreshes_inputs_and_drops_failed_replay(graph_protocol):
    from agentfem.time import _cuda_step
    from agentfem.time._resident_state import WindowStorage
    torch = graph_protocol
    stats = {}
    graphs = _cuda_step.WindowGraphs(stats)
    banks = [torch.zeros(1) for _ in range(2)]
    store = WindowStorage("torch-cpu")

    def apply(i, count=5, dt=1., fail=False):
        x = banks[i % 2]
        x.fill_(i)
        y, cursor = store.stage_motion(np.full(count, i+1.))
        flag = torch.tensor(True)
        copied = []

        def update(state):
            value = state[0] + dt * y[cursor]
            cursor.add_(1)
            return (value, state[-1] & (value < 15.).all()), (value,)

        def observe(t, result):
            if fail:
                raise RuntimeError("observer failed")
            copied.append(result[0].item())

        graphs.run(torch, (x, flag), update, count, observe, dt=dt, motion=(y, cursor))
        assert copied == [i + dt*j*(i+1) for j in range(1, count+1)]
        assert bool(flag) == (copied[-1] < 15.)

    for i in range(6):
        apply(i)
    assert stats["graph_captures"] == 2 and stats["graph_hits"] == 4
    apply(6, count=4)
    apply(7, count=1)
    assert stats["graph_captures"] == 2 and stats["graph_hits"] == 6
    apply(8, dt=.5)
    apply(9, count=9)
    assert stats["graph_slots"] == 2 and stats["graph_captures"] == 4
    assert store.stats["motion_allocations"] == 2
    with pytest.raises(RuntimeError, match="observer failed"):
        apply(11, count=4, fail=True)
    assert stats["graph_slots"] == 0
    apply(0)
    assert stats["graph_captures"] == 5


def test_replay_protocol_reuses_motion_across_damage_reversal_and_rejection(graph_protocol, monkeypatch):
    from validation.portability.verify_resident_finite import motions, specimen

    body, nodes = specimen("torch-cpu")
    control, _ = specimen("torch-cpu")
    monkeypatch.setattr(body.storage, "device", "cuda")
    monkeypatch.setattr(graph_protocol.cuda, "current_device", lambda: body.storage.target.index)

    def compare(size):
        table = motions(nodes, size, control.completed)[0]
        expected = control.advance(.0001, size, motion=table, record_contact=True)
        actual = body.advance(.0001, size, motion=table, record_contact=True, capture=True)
        for name, values in expected.items():
            np.testing.assert_array_equal(actual[name], values, err_msg=name)

    for size in (8, 8, 1, 7, 4, 12, 11, 1, 9):
        compare(size)
    stats = body.storage.stats
    assert stats["motion_allocations"] == 2
    assert stats["graph_captures"] == 4 and stats["graph_hits"] == 5
    before = body.snapshot()
    bad = motions(nodes, 4, body.completed)[0]
    bad[-1, -3, 0] = 2.
    with pytest.raises(ValueError, match="Rejected window"):
        body.advance(.0001, 4, motion=bad, capture=True)
    assert body.snapshot()["checksum"] == before["checksum"]
    assert stats["graph_slots"] == 0
    compare(8)
