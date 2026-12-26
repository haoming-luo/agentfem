# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise supplemental precompilation on a trusted CI host only."""
import sys
from pathlib import Path

import ufl
from agentfem.backends import _compiled_forms as pack
from agentfem.backends._newton import automatic_tangent
if __package__:
    from .build_forms import build
    from .coupled_fields import model
else:
    from build_forms import build
    from coupled_fields import model


def integrals():
    # Use the same small mesh to enumerate signatures for every refinement.
    for k, source in ((1, 1), (2, 2), (0, 1)):
        step, exact, measure = model(2, k, source)
        residual = step.problem.residual_form
        yield residual
        yield automatic_tangent(residual, step.current)
        values = tuple(step.problem.unknown.snapshots().values())
        for value, reference in zip(values, exact, strict=True):
            error = value - reference
            yield ufl.inner(error, error) * measure
        yield sum(values) * measure


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), extra=integrals())
    print("Target ABI:", pack.identity())
