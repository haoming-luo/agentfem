# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Convergence order used by the original heat-flow regressions."""

import numpy as np


def pomi_order(h, errors):
    """Slope of the continuous L2 fit to the piecewise-linear log-log curve.

    Unlike a pointwise least-squares fit, this is the projection in
    procedur/@pomi.procedur:29-62. Integrate the quadratic product exactly.
    """
    x = np.log10(h / h[0])
    y = np.log10(errors)
    width = np.abs(np.diff(x))
    x -= (x[0] + x[-1]) / 2
    y -= y[0]
    numerator = np.dot(width, (2 * x[:-1] + x[1:]) * y[:-1] + (x[:-1] + 2 * x[1:]) * y[1:]) / 6
    return 12 * numerator / width.sum() ** 3
