# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure the accepted-step motion recorder only, not a time integrator."""

import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from mpi4py import MPI

from agentfem import fields, mesh, results
from agentfem._transient_problems import _record_transient_history


def measure(state, sites, templates, frames):
    """Include Python channel evaluation and reductions, exclude field updates."""
    comm = state.u.function_space.mesh.comm
    channels = tuple(channel for i, x in enumerate(sites)
                     for channel in results.dynamic_history(f"p{i}", at=x))
    step = SimpleNamespace(state=state, history_records=[], history_requests=channels)
    factors = (np.arange(frames) % 21 - 10) / 10
    elapsed = []
    for t, factor in enumerate(factors):
        for field, initial in zip((state.u, state.v, state.a), templates, strict=True):
            np.multiply(initial, factor, out=field.x.array)
        start = perf_counter()
        _record_transient_history(step, t)
        elapsed.append(perf_counter() - start)

    # The manufactured trilinear solution is evaluated without a mesh lookup.
    base = np.array([[[j * (x + 2*y), j * (z-y), j * (1+x*y)] for j in (1, 2, 3)]
                     for x, y, z in sites])
    xyz = base[None] * factors[:, None, None, None]
    length = np.linalg.norm(xyz, axis=-1, keepdims=True)
    expected = np.concatenate((xyz, length, np.maximum.accumulate(length, axis=0)),
                              axis=-1).reshape(frames, -1)
    values = np.array([list(row.values())[1:] for row in step.history_records])
    np.testing.assert_allclose(values, expected, atol=8e-15, rtol=8e-15)
    return dict(first_s=comm.allreduce(elapsed[0], op=MPI.MAX),
                frame_s=comm.allreduce(sum(elapsed[1:]) / (frames-1), op=MPI.MAX),
                max_error=float(np.max(np.abs(values - expected))))


def main():
    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (14, 10, 6), cell_type="hexahedron")
    u = fields.displacement(domain, degree=1).value
    state = SimpleNamespace(u=u, v=u.copy(), a=u.copy())
    templates = []
    for j, field in enumerate((state.u, state.v, state.a), 1):
        field.interpolate(lambda x, scale=j: scale * np.array(
            [x[0] + 2*x[1], x[2] - x[1], 1 + x[0]*x[1]]))
        templates.append(field.x.array.copy())
    sites = ((.25, .375, .125), (.35, .875, .55), (.4, .8, .5), (.125, .5, .875))
    measure(state, sites, templates, 3)
    samples = [measure(state, sites, templates, 201) for _ in range(5)]
    if domain.comm.rank == 0:
        print(json.dumps(dict(ranks=domain.comm.size, frames=201, channels=60,
                              median_frame_s=median(s["frame_s"] for s in samples),
                              samples=samples), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
