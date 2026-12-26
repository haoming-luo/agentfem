# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise supplemental precompilation on a trusted CI host only."""
import sys
from pathlib import Path

from agentfem.backends import _compiled_forms as pack
if __package__:
    from .build_forms import build, problem_integrals
    from .coupled_fields import model
    from . import mixed_equations as mixed
else:
    from build_forms import build, problem_integrals
    from coupled_fields import model
    import mixed_equations as mixed


def integrals():
    # Use the same small mesh to enumerate signatures for every refinement.
    for k, source in ((1, 1), (2, 2), (0, 1)):
        step, exact, measure = model(2, k, source)
        values = tuple(step.problem.unknown.snapshots().values())
        yield from problem_integrals(step.problem, measure=measure, totals=(sum(values),),
                                 norms=(v-r for v, r in zip(values, exact, strict=True)))
    for factory in (mixed.coupled, mixed.stokes, mixed.fourth):
        problem, exact, dx = factory(2)
        values = tuple(problem.unknown.snapshots().values())
        norms, totals = mixed.observables(values, exact, flow=factory is mixed.stokes)
        yield from problem_integrals(problem, measure=dx, norms=norms, totals=totals)


if __name__ == "__main__":
    build(pack.directory(), Path(sys.argv[1]), extra=integrals())
    print("Target ABI:", pack.identity())
