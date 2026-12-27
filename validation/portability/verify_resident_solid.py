# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Two 3D bodies, shared nodes, plastic history and moving triangular contact."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np

from agentfem.boundary_models.rigid import _closest_point_on_triangle
from agentfem.constitutive.plasticity import (
    J2LinearIsotropicHardening, J2TabulatedIsotropicHardening, TabulatedIsotropicHardening,
)
from agentfem.mechanics._resident_solid import ResidentSolid


DT, STEPS = .004, 112


def _block(n, depth):
    nodes = np.arange((depth+1)*n*n).reshape(depth+1, n, n)
    origin = nodes[:-1, :-1, :-1].reshape(-1)
    ring = np.array([1, n+1, n, n*n+n, n*n, n*n+1, 1])
    local = np.column_stack((np.zeros(6, int), ring[:-1], ring[1:], np.full(6, n*n+n+1)))
    return nodes, (origin[:, None, None] + local).reshape(-1, 4)


def model(n, *, tabulated=False):
    """Two layers per body. Offset meshes meet away from edges and vertices."""
    if not 2 <= n <= 64:
        raise ValueError("Expected 2..64 divisions.")
    lower, first = _block(n+1, 2)
    upper, second = _block(n, 2)
    z, y, x = np.indices(lower.shape, dtype=float)
    relief = .035*np.sin(.6*x)*np.cos(.7*y)
    a = np.column_stack((x.ravel(), y.ravel(), (z-2+relief).ravel()))
    z, y, x = np.indices(upper.shape, dtype=float)
    x += .32
    y += .63
    surface = relief[-1]
    h = .37*surface[:-1, :-1] + .31*surface[1:, :-1] + .32*surface[1:, 1:]
    b = np.column_stack((x.ravel(), y.ravel(), (z+h+.006).ravel()))
    origin = lower[-1, :-1, :-1].ravel()
    faces = (origin[:, None, None] + np.array(
        [[0, 1, n+2], [0, n+2, n+1]])).reshape(-1, 3)
    positions = np.concatenate((a, b))
    velocity = np.zeros_like(positions)
    velocity[:len(a), 2] = .04
    velocity[len(a):] = [.012, -.007, -.04]
    law = (J2TabulatedIsotropicHardening(100., .25, TabulatedIsotropicHardening(
        (0., .0005, .003), (.1, .106, .11))) if tabulated else
        J2LinearIsotropicHardening(100., .25, .1, hardening_modulus=3.))
    return dict(xyz=positions, cells=np.concatenate((first, second+len(a))), velocity=velocity,
                density=1., law=law, query=upper[0].ravel()+len(a), faces=faces,
                penalty=180., motion=.05)


def _mass(data):
    cells = data["cells"]
    matrix = np.ones((len(cells), 4, 4))
    matrix[:, :, 1:] = data["xyz"][cells]
    volume = np.linalg.det(matrix) / 6.
    mass = np.zeros(len(data["xyz"]))
    np.add.at(mass, cells, volume[:, None] * data["density"] / 4.)
    return mass, volume, matrix


def scalar(data, steps):
    """Slow oracle with exhaustive closest features, point laws and scatter-add."""
    mass, volume, matrix = _mass(data)
    xyz, cells, query = (data[k] for k in ("xyz", "cells", "query"))
    g = np.linalg.inv(matrix)[:, 1:, :]
    v = data["velocity"].copy()
    u, a = np.zeros_like(v), np.zeros_like(v)
    gaps = np.empty((steps, len(query)))
    forces = np.empty((steps, len(query), 3))
    states = [None] * len(cells)
    for step in range(steps):
        loads = forces[step]
        u += DT * (v + .5 * DT * a)
        strain = g @ u[cells]
        updates = [data["law"].update(.5*(e+e.T), old)
                   for e, old in zip(strain, states, strict=True)]
        states = [r.state for r in updates]
        stress = np.stack([r.stress for r in updates])
        residual = np.zeros_like(v)
        np.add.at(residual, cells, volume[:, None, None]*(g.swapaxes(1, 2) @ stress))
        pos = xyz + u
        for k, node in enumerate(query):
            point = pos[node]
            faces = data["faces"]
            closest = np.array([_closest_point_on_triangle(point, *pos[f]) for f in faces])
            j = np.argmin(np.linalg.norm(closest-point, axis=1))
            face = faces[j]
            tri = pos[face]
            normal = np.cross(tri[1]-tri[0], tri[2]-tri[0])
            normal /= np.linalg.norm(normal)
            weights = np.linalg.lstsq(np.vstack((tri.T, np.ones(3))),
                                      np.r_[closest[j], 1.], rcond=None)[0]
            assert weights.min() > 0.
            gaps[step, k] = normal @ (point-closest[j])
            loads[k] = -data["penalty"] * min(gaps[step, k], 0.) * normal
            residual[node] -= loads[k]
            residual[face] += weights[:, None] * loads[k]
        updated = -residual / mass[:, None]
        v += .5 * DT * (a + updated)
        a = updated
    return dict(u=u, v=v, a=a, stress=stress, gaps=gaps[-1], contact_force=loads,
                gap_history=gaps, force_history=forces,
                residual=residual, contact_energy=.5*data["penalty"]*np.minimum(0., gaps[-1])**2,
                peeq=np.array([s.equivalent_plastic_strain for s in states]),
                plastic=np.stack([s.plastic_strain for s in states]))


def compare(result, control, data):
    errors = {}
    for name, ref in control.items():
        actual = result[name]
        np.testing.assert_allclose(actual, ref, rtol=2.e-10, atol=2.e-12, equal_nan=False)
        errors[name] = float(np.max(np.abs(actual-ref)))
    np.testing.assert_array_equal(result["gap_history"] < 0., control["gap_history"] < 0.)
    mass = _mass(data)[0]
    imbalance = mass @ (result["v"]-data["velocity"])
    np.testing.assert_allclose(imbalance, 0., atol=2.e-12*max(1., mass.sum()))
    errors["momentum_per_mass"] = float(np.linalg.norm(imbalance)/mass.sum())
    return errors


def _check_graph(data, expected):
    # A failed window after yielding must not leave trial history behind.
    solid = ResidentSolid(**(data | dict(motion=.007)), device="cuda")
    head = solid.advance(DT, 29, record_contact=True, capture=True)
    if not head["peeq"].max() > 0:
        raise AssertionError("Rollback must be checked after yield.")
    try:
        solid.advance(DT, 65, capture=True)
    except ValueError as error:
        if "Rejected window" not in str(error) or solid.completed != 29:
            raise
    else:
        raise AssertionError("Out-of-budget graph accepted.")
    tail = solid.advance(DT, 11, record_contact=True, capture=True)
    for name in ("gap_history", "force_history"):
        tail[name] = np.concatenate((head[name], tail[name]))
    return compare(tail, expected, data)


def verify_composition(device, *, capture=False):
    """Check two regional histories, moving supports, restart and two contact laws.

    Deliberately tiny, no DOLFINx dependency. These are correctness tests,
    not timed data. They share the actual integrator with the installed Step.
    """
    from agentfem.constitutive.viscoelasticity import IsotropicGeneralizedMaxwell

    law = J2LinearIsotropicHardening(100., .25, .1, hardening_modulus=3.)
    prony = IsotropicGeneralizedMaxwell(40., 12., [4.], [2.], [.012])
    xyz = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
    data = dict(xyz=xyz, cells=np.array([[0, 1, 2, 3], [1, 2, 3, 4]]),
                velocity=np.zeros_like(xyz), density=[1., 1.5], constrained=np.arange(xyz.size),
                law=((law, [0]), (prony, [1])))
    motion = np.zeros((18, xyz.size, 3))
    levels = np.r_[np.arange(1, 9), np.arange(7, -3, -1)]*.002
    motion[:, ::3, 0] = levels[:, None]*xyz[:, 0]
    stress = []
    j, v = None, prony.initial_state()
    for level in levels:
        strain = np.diag([level, 0., 0.])
        plastic = law.update(strain, j)
        viscous = prony.update(v, strain, DT)
        j, v = plastic.state, viscous.state_new
        stress.append(np.stack([plastic.stress, viscous.stress]))

    control = ResidentSolid(**data).advance(DT, len(levels), motion=motion)
    # The same two histories drive all the fixed and moving DOFs. Change
    # observation cadence after saving so the last two windows reuse both banks.
    groups = np.zeros(xyz.size, dtype=np.int64)
    groups[::3] = xyz[:, 0]
    compact = motion[:, [0, 3]]
    trial = ResidentSolid(**data, device=device, motion_groups=groups)
    first = trial.advance(DT, 9, motion=compact[:9], capture=capture)
    np.testing.assert_allclose(first["stress"], stress[8], rtol=2.e-10, atol=2.e-12)
    snapshot = trial.snapshot()
    for start, stop in ((9, 14), (14, 15), (15, 18)):
        split = trial.advance(DT, stop-start, motion=compact[start:stop], capture=capture)
        np.testing.assert_allclose(split["stress"], stress[stop-1], rtol=2.e-10, atol=2.e-12)
    if capture:
        stats = trial.storage.stats
        assert stats["graph_captures"] == stats["graph_hits"] == 2
        assert stats["motion_allocations"] == 1
    resumed = ResidentSolid(**data, device=device)
    resumed.restore(snapshot)
    out = resumed.advance(DT, 9, motion=motion[9:], capture=capture)
    np.testing.assert_allclose(out["stress"], stress[-1], rtol=2.e-10, atol=2.e-12)
    for name, expected in control.items():
        np.testing.assert_allclose(out[name], expected, rtol=2.e-10, atol=2.e-12)
        np.testing.assert_array_equal(out[name], split[name], err_msg=name)
    if not (out["R0_peeq"].min() > 0 and out["R1_dissipated_energy"].min() > 0):
        raise AssertionError("Both regions must activate.")
    errors = dict(history=float(abs(out["stress"]-stress[-1]).max()))

    impact = model(2, tabulated=True)
    faces, query = impact.pop("faces"), impact.pop("query")
    p, limit = impact.pop("penalty"), impact.pop("motion")
    quad = np.column_stack((faces[::2], faces[1::2, -1]))
    impact["interactions"] = tuple(dict(faces=surface, query=query, penalty=p/2, motion=limit)
                                   for surface in (faces, quad))

    def run(target, graph):
        instance = ResidentSolid(**impact, device=target)
        return instance.advance(DT, 40, record_contact=True, capture=graph)

    observed, ref = run(device, capture), run("cpu", False)
    np.testing.assert_array_equal(observed["gap_history"] < 0., ref["gap_history"] < 0.)
    if not (ref["gap_history"].min(axis=0) < 0.).all():
        raise AssertionError("Every secondary node must make contact.")
    for name, expected in ref.items():
        np.testing.assert_allclose(observed[name], expected, rtol=2.e-10, atol=2.e-12)
    errors["combined_contact"] = float(abs(observed["force_history"]-ref["force_history"]).max())
    return errors


def qualify(n, repeats, device):
    if repeats < 1:
        raise ValueError("Need at least one timing.")
    composition = verify_composition(device)
    small = model(2, tabulated=True)
    trial = ResidentSolid(**small, device=device).advance(DT, 40, record_contact=True)
    expected = scalar(small, 40)
    oracle = compare(trial, expected, small)
    data = model(n)

    windows = []

    def run(target, capture=False):
        if target == "cuda":
            import torch
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        solid = ResidentSolid(**data, device=target)
        result = solid.advance(DT, STEPS, record_contact=True, capture=capture)
        elapsed = (perf_counter() - start)*1000
        row = dict(device=target, graph=capture, elapsed_ms=elapsed, **solid.storage.stats)
        if target == "cuda":
            row["peak_extra_tensor_bytes"] = torch.cuda.max_memory_allocated() - baseline
        windows.append(row)
        return result, elapsed

    control, _ = run("cpu")
    hit = control["gap_history"] < 0.
    if hit[0].any() or not hit.any() or not (hit[:-1] & ~hit[1:]).any() or control["peeq"].max() <= 0:
        raise ArithmeticError("Expected impact, plastic flow and separation.")
    first, _ = run(device)
    errors = compare(first, control, data)
    cpu, target, tensor, graph = [], [], [], []
    if device == "cuda":
        compare(run("torch-cpu")[0], control, data)
        recovery = _check_graph(small, expected)
        captured, _ = run(device, True)
        graph_errors = compare(captured, control, data)
        for key in first:
            np.testing.assert_array_equal(first[key], captured[key])

    for i in range(repeats):
        order = [(cpu, "cpu", False), (target, device, False)]
        if device == "cuda":
            order.extend([(tensor, "torch-cpu", False), (graph, device, True)])
        for row, mode, capture in (order[::-1] if i % 2 else order):
            trial, elapsed = run(mode, capture)
            compare(trial, control, data)
            if mode == device:
                for key in first:
                    np.testing.assert_array_equal(trial[key], first[key])
            row.append(elapsed)
    result = dict(device=device, composition=composition, cells=len(data["cells"]), nodes=len(data["xyz"]),
                  queries=len(data["query"]), faces=len(data["faces"]), dt=DT, steps=STEPS,
                  peak_force=float(np.linalg.norm(control["force_history"], axis=-1).max()),
                  repeatable=True, windows=windows, numpy_version=str(np.__version__),
                  scalar_max_abs=oracle, numpy_max_abs=errors, peak_peeq=float(control["peeq"].max()),
                  peak_active=int(hit.sum(axis=1).max()), numpy_ms=cpu, target_ms=target,
                  timing="mesh preflight, search plan, upload, integration and readback, excluding checks",
                  nvidia_verified=device == "cuda")
    if device != "cpu":
        import torch
        result.update(torch=str(torch.__version__), speedup=median(cpu)/median(target))
        if device == "cuda":
            result.update(graph_composition=verify_composition(device, capture=True),
                          gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                          tensor_cpu_ms=tensor, tensor_cpu_threads=torch.get_num_threads(),
                          speedup_vs_tensor=median(tensor)/median(target), graph_ms=graph,
                          graph_vs_tensor=median(tensor)/median(graph),
                          graph_vs_numpy=median(cpu)/median(graph),
                          graph_vs_eager=median(target)/median(graph),
                          graph_max_abs=graph_errors, graph_recovery_max_abs=recovery,
                          graph_equals_eager=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "torch-cpu", "cuda"), required=True)
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    record = qualify(args.size, args.repeats, args.device)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(json.dumps(record, allow_nan=False))
