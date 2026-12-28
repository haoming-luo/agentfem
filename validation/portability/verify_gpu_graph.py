# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare two host reduction paths using four assembled J2 tangent matrices."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from dolfinx import fem
import numpy as np

from agentfem import solvers
from agentfem.backends._cudss import _FreeRows
import j2
from verify_gpu import hardware


def compare(n):
    step = j2.specimen(divisions=(3 * n, 2 * n, 2 * n))
    step.solver_options = replace(
        step.solver_options,
        relative_tolerance=1e-13,
        linear_solver=solvers.direct_solver(package="mumps"),
    )
    free = np.ones(step.solution.x.array.size, dtype=bool)
    for bc in step.bcs:
        free[bc.dof_indices()[0]] = False
    inputs = []
    for i in (1, 3, 4, 6):
        step.solve(until=i / 8)
        m = fem.assemble_matrix(step.tangent_form)
        inputs.append(m.to_scipy().copy())
    assert inputs[0].format == "bsr"

    # Time just the assembly-to-free-matrix handoff. Input matrices have
    # already been assembled. No LU factorization or device calls here.
    def bench(block):
        mapping = None
        total = 0
        checks = []
        for i in range(24):
            matrix = inputs[i % 4]
            start = perf_counter_ns()
            a = matrix if block else matrix.tocsr(copy=True)
            if mapping is None:
                mapping = _FreeRows(a, free)
            else:
                assert mapping.matches(a, free)
            values = mapping.gather(a)
            elapsed = perf_counter_ns() - start
            if i == 0:
                first = elapsed
            total += elapsed
            if i < 4:
                checks.append(values)
        return total / 1e6, first / 1e6, checks

    times = {k: [] for k in ("csr", "block")}
    for i in range(10):
        records = {}
        for method in list(times) if i % 2 == 0 else list(reversed(times)):
            t, first, values = bench(method == "block")
            records[method] = values
            if i >= 2:
                times[method].append([t, first])
        for a, b in zip(*records.values(), strict=True):
            assert all(
                getattr(a, f).tobytes() == getattr(b, f).tobytes()
                for f in ("indptr", "indices", "data")
            )

    def size(a):
        return a.indptr.nbytes + a.indices.nbytes

    return dict(
        elements=12 * n**3,
        free=int(free.sum()),
        nnz=inputs[0].nnz,
        bsr_graph=size(inputs[0]),
        csr_graph=size(inputs[0].tocsr()),
        samples_ms=times,
        median_ms={k: median(x[0] for x in v) for k, v in times.items()},
        paired=median(a[0] / b[0] for a, b in zip(*times.values(), strict=True)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    env = hardware("cpu")
    env.pop("module")
    report = dict(environment=env, rows=[compare(n) for n in range(1, 7)])
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2))
