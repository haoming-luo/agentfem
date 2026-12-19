# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Absolute prescribed-displacement updates shared by incremental solvers."""

import numpy as np
from petsc4py import PETSc


def scale_prescribed_values(prescribed_values, factor: float) -> None:
    """Rebuild each value from its target so a cutback never compounds the last trial."""

    for constant, target, _boundary_condition in prescribed_values:
        prescribed = factor * target
        constant.value = (
            PETSc.ScalarType(prescribed.item())
            if prescribed.ndim == 0 or prescribed.size == 1
            else np.asarray(prescribed, dtype=PETSc.ScalarType)
        )


__all__ = ()
