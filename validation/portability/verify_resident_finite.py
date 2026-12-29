# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed total-Lagrangian control. No case files or optional CPU dependencies."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from agentfem import constitutive as laws
from agentfem.mechanics._resident_solid import ResidentSolid


def specimen(device):
    """Two disjoint blocks, shared pressure and distributed sliding tractions."""
    corners = np.indices((2, 2, 2))[::-1].reshape(3, 8).T.astype(float)
    xyz = np.vstack((corners, corners * [.5, .5, .75] + [.25, .25, 1.002]))
    matrix = laws.neo_hookean(young=75., poisson=.25, density=2.)
    fiber = laws.fiber_damage(matrix=matrix, directions=((1., 0., 0.), (0., 1., 0.)),
                              stiffness=(100., 50.), onset_energy=(.005, .01),
                              failure_energy=(.05, .12))
    interaction = dict(query=np.arange(8, 12), faces=np.array([[4, 5, 7, 6]]),
                       motion=.18, friction=.25, slip_speed=1.)
    return ResidentSolid(xyz, np.arange(16).reshape(2, 8), np.zeros_like(xyz),
                         density=2., device=device, constrained=np.arange(48),
                         law=((matrix, np.arange(8)), (fiber, np.arange(8, 16))),
                         interactions=tuple(dict(interaction, penalty=p) for p in (10., 20.))), xyz


def motions(nodes, steps, offset):
    """Periodic stretch and reversal while sliding, with opening and recontact."""
    phase = (np.arange(steps) + offset + 1) * (2*np.pi/64)
    extension = .06 * (1 - np.cos(phase))
    slip = .04 * np.sin(phase)
    depth = -.006 * (1 - np.cos(phase))
    trace = np.zeros((steps, nodes.size, 3))
    trace[:, 24::3, 0] = slip[:, None] + extension[:, None]*(nodes[8:, 0] - .5)
    trace[:, 26::3, 0] = depth[:, None]
    return trace, extension, slip, depth


def check(fields, extension, slip, depth, dt):
    # Exact sliding on a stationary plane. The flux is calculated from the
    # analytical signed gap and previous *material* position of each node.
    signs = np.array([-.25, .25, -.25, .25])
    delta = np.diff(slip[:, None] + extension[:, None]*signs, axis=0, prepend=0.)
    normal = (np.maximum(0., -(.002+depth))[:, None, None]
              * np.array([10., 20.])[None, :, None])
    shear = -.25 * normal * np.tanh(delta[:, None, :]/dt)
    work = -(shear * delta[:, None, :]).sum(axis=0).ravel()
    np.testing.assert_allclose(fields["friction_work"], work, atol=2.e-13, rtol=2.e-11)
    np.testing.assert_allclose(fields["tangential_force"][:, 0], shear[-1].ravel(), atol=2.e-12)
    np.testing.assert_allclose(fields["R1_damage"][:, 0], 1., atol=1.e-13)
    np.testing.assert_allclose(fields["R1_damage"][:, 1], 0., atol=1.e-13)
    np.testing.assert_allclose(fields["R1_dissipated_energy"][:, 0], .05, atol=1.e-13)
    np.testing.assert_allclose(fields["residual"].sum(axis=0), 0., atol=2.e-12)
    # The failed fiber no longer carries tension. The compressible matrix
    # alone sets the nominal stress in constrained uniaxial extension.
    stretch = 1 + extension[-1]
    p = 30 * (stretch - 1/stretch) + 30 * np.log(stretch)/stretch
    np.testing.assert_allclose(fields["first_piola"][8:, 0, 0], p, atol=1.e-12)
    return float(np.max(np.abs(fields["friction_work"] - work)))


def sequence(device, *, capture, windows, size=8):
    body, nodes = specimen(device)
    dt = .0001
    motion, *history = motions(nodes, windows*size, 0)
    samples = []
    times = []
    if capture:
        import torch
        torch.cuda.synchronize()
    for i, table in enumerate(motion.reshape(windows, size, -1, 3)):
        start = perf_counter()
        result = body.advance(dt, size, motion=table, capture=capture)
        times.append((perf_counter() - start) * 1.e3)
        if i == windows//2 - 1:
            snapshot = body.snapshot()
        if capture:
            samples.append(torch.cuda.memory_allocated())
    error = check(result, *history, dt)
    stats = dict(body.storage.stats)
    if capture:
        assert stats["graph_hits"] == windows - 2 and stats["graph_captures"] == 2
        assert stats["graph_slots"] == 2 and stats["graph_replays"] == windows*size - 6
        if len(samples) >= 8:
            assert max(samples[4:]) - min(samples[4:]) <= 1024*1024, samples
    counts = dict(measurements=stats, friction_abs=error, first_ms=times[:2],
                  steady_ms=float(np.median(times[2:])), active_bytes=samples)
    resumed, _ = specimen(device)
    resumed.restore(snapshot)
    # Change observation cadence after restart. Both banks see a full
    # window before irregular splits, including a single-increment prefix.
    tail = motion[snapshot["completed"]:].reshape(-1, size, nodes.size, 3)
    for i, table in enumerate(tail):
        pieces = (table,) if i < 2 else (table[:1], table[1:])
        for piece in pieces:
            restarted = resumed.advance(dt, len(piece), capture=capture, motion=piece)
    for key, value in result.items():
        np.testing.assert_array_equal(value, restarted[key], err_msg=key)
    counts["restart_measurements"] = dict(resumed.storage.stats)
    if device != "cpu":
        assert resumed.storage.stats["motion_allocations"] == 1
    if capture:
        assert resumed.storage.stats["graph_captures"] == 2
        assert resumed.storage.stats["graph_hits"] == 2*(len(tail) - 2)
    counts["restart_exact"] = True
    # A failed *cache hit* must not publish any partially updated history.
    before = body.snapshot()
    bad = motion[:size - 1].copy()
    bad[-1, -3, 0] = 2.
    try:
        body.advance(dt, len(bad), capture=capture, motion=bad)
    except ValueError as exc:
        if "Rejected window" not in str(exc):
            raise
    else:
        raise AssertionError("Inverted configuration was accepted.")
    assert body.snapshot()["checksum"] == before["checksum"]
    recovery = motions(nodes, size, windows*size)[0]
    retry = body.advance(dt, size, motion=recovery, capture=capture)
    uninterrupted = resumed.advance(dt, size, motion=recovery, capture=capture)
    for key, value in retry.items():
        np.testing.assert_array_equal(value, uninterrupted[key], err_msg=key)
    counts["retry_exact"] = True
    return result, counts


def sliding_impact(device, capture=False):
    """A dynamic free surface, with strong supports and no imposed trajectory."""
    from tempfile import TemporaryDirectory
    from agentfem import time
    if __package__:
        from .verify_resident_project import _impact_step
    else:
        from verify_resident_project import _impact_step

    def make():
        material = laws.matrix_damage(matrix=laws.neo_hookean(young=100., poisson=0., density=2.),
                                      onset_energy=.00008, failure_energy=.0025)
        policy = time.ResidentExecution(device=device, window=16, capture=capture, adaptive_search=True)
        return _impact_step(policy, .003, law=material, dt=.00025, steps=192, sliding=True)

    uninterrupted = make()
    result = uninterrupted.solve_result()
    latest = uninterrupted.residual.latest
    body = uninterrupted.residual.body
    with TemporaryDirectory() as directory:
        partial = make()
        partial.run(until_step=105)
        path = partial.save_checkpoint(Path(directory) / "contact")
        resumed = make()
        resumed.load_checkpoint(path)
        resumed.run()
    for key, value in latest.items():
        np.testing.assert_array_equal(value, resumed.residual.latest[key], err_msg=key)
    damage = result.field("STATE_DAMAGE")
    work = result.field("CFRIC_WORK")
    assert 0. < damage.max() < 1. and np.all(work > 0.)
    assert body.storage.stats["contact_rebuilds"] > 0
    reaction = result.field("RF")
    inertia = body.elements.mass[:, None] * latest["a"]
    current = uninterrupted.state.u.function_space.tabulate_dof_coordinates() + latest["u"]
    force = np.sum(reaction-inertia, axis=0)
    moment = np.cross(current, reaction-inertia).sum(axis=0)
    np.testing.assert_allclose(force, 0., atol=2.e-12)
    np.testing.assert_allclose(moment, 0., atol=2.e-12)
    return latest, dict(max_damage=float(damage.max()), friction_work=float(work.sum()),
                        max_force=float(abs(force).max()), max_moment=float(abs(moment).max()),
                        restart_exact=True, measurements=dict(body.storage.stats))


def qualify(device, windows=16):
    if windows < 8:
        raise ValueError("Use at least eight windows.")
    ref, data = sequence("cpu", capture=False, windows=windows)
    report = {"cpu": data}
    impact, data["free_impact"] = sliding_impact("cpu")
    if device != "cpu":
        for capture in ((False, True) if device == "cuda" else (False,)):
            actual, entry = sequence(device, capture=capture, windows=windows)
            for key, value in ref.items():
                np.testing.assert_allclose(actual[key], value, rtol=2.e-10, atol=2.e-12, err_msg=key)
            entry["max_abs"] = {k: float(np.max(abs(v-actual[k]))) for k, v in ref.items()}
            if device == "cuda":
                other, entry["free_impact"] = sliding_impact(device, capture=capture)
                for key, value in impact.items():
                    np.testing.assert_allclose(other[key], value, rtol=1.e-9, atol=2.e-11, err_msg=key)
                entry["free_impact"]["max_abs"] = {
                    k: float(abs(v-other[k]).max()) for k, v in impact.items()}
            report["graph" if capture else device] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "torch-cpu", "cuda"], required=True)
    parser.add_argument("--windows", type=int, default=16)
    args = parser.parse_args()
    args.output.write_text(json.dumps(qualify(args.device, args.windows), indent=2, allow_nan=False))
