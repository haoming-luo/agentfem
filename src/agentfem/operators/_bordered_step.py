# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Newton correction for a field coupled to one scalar balance equation."""

import numpy as np


def bordered_step(solve, residual, column, row, diagonal, imbalance):
    """Reuse one factorization; row need not equal column (e.g. friction)."""
    y, z = solve(np.column_stack((-residual, column))).T
    coupling = row @ z
    slope = diagonal - coupling
    if not np.isfinite(slope) or abs(slope) <= 64 * np.finfo(float).eps * (
        abs(diagonal) + abs(coupling)
    ):
        raise RuntimeError("Singular scalar balance tangent.")
    scalar = (-imbalance - row @ y) / slope
    return y - z * scalar, scalar
