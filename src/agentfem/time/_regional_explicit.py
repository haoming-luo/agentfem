# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Research helpers for two-rate trials, not an admitted Step or stability proof.

Each element belongs to one force group. Nodes, velocity and inertia are
shared. An event drifts first, evaluates all due forces at the same position,
then applies the indicated impulse weights. Only the two endpoints have a
synchronized velocity and history. Trial/rollback belongs to the caller.
"""

from dataclasses import dataclass
from math import isfinite, lcm

import numpy as np


@dataclass(frozen=True)
class RegionalEvent:
    tick: int
    ticks: int
    drift: float
    # Zero weight means the group is not evaluated. Tick zero uses accepted
    # forces, never a fictitious constitutive update with dt=0.
    fine_weight: float
    coarse_weight: float

    @property
    def balance_weight(self):
        return self.coarse_weight - self.fine_weight


def interface_balance(fine_residual, coarse_residual):
    """Center the two shared-node forces once at the start of a common interval.

    Apply -wf*Rf - wc*Rc + (wc-wf)*balance to momentum. This integrates
    opposite constant prestresses without artificial intermediate motion.
    The correction sums to zero over a common interval, NOT necessarily at
    each event. It does not guarantee angular momentum or energy conservation.
    Do not reuse a balance across intervals, repartitioning or retries.
    """
    fine = np.asarray(fine_residual)
    coarse = np.asarray(coarse_residual)
    if (fine.shape != coarse.shape or fine.ndim != 2 or not fine.shape[1]
            or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all()
                   for a in (fine, coarse))):
        raise ValueError("Expected matching finite shared-node residuals.")
    return .5 * coarse.astype(float, copy=False) - .5 * fine.astype(float, copy=False)


def regional_events(duration, *, fine_steps, coarse_steps, fine_limit, coarse_limit):
    """Merge two uniform clocks exactly, including both half kicks."""
    if any(type(n) is not int or n <= 0 for n in (fine_steps, coarse_steps)):
        raise ValueError("Positive integer step counts required.")
    if coarse_steps > fine_steps:
        raise ValueError("The fine clock must run at least as often as the coarse clock.")
    for x in (duration, fine_limit, coarse_limit):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x) or x <= 0:
            raise ValueError("Positive finite duration and ceilings required.")
    h, H = duration / fine_steps, duration / coarse_steps
    if h > fine_limit or H > coarse_limit:
        raise ValueError("Regional clock exceeds a declared increment ceiling.")
    ticks = lcm(fine_steps, coarse_steps)
    if duration / ticks == 0 or h / 2 == 0:
        raise ValueError("Regional clock underflows.")
    df, dc = ticks // fine_steps, ticks // coarse_steps

    def events():
        i = j = last = 0
        while min(i, j) <= ticks:
            tick = min(i, j)
            weight = .5 if tick in (0, ticks) else 1.
            yield RegionalEvent(tick, ticks, duration * ((tick-last) / ticks),
                                h * weight if i == tick else 0.,
                                H * weight if j == tick else 0.)
            if i == tick:
                i += df
            if j == tick:
                j += dc
            last = tick

    return events()


def interior_cells(cell_nodes, *, protected_nodes, eligible_cells, rings=1):
    """Erode a candidate region by shared-node rings, retaining original order."""
    nodes = np.asarray(cell_nodes)
    protected = np.asarray(protected_nodes)
    eligible = np.asarray(eligible_cells)
    if (nodes.ndim != 2 or not nodes.size or nodes.dtype.kind not in "iu"
            or protected.ndim != 1 or protected.dtype.kind != "b"
            or eligible.shape != (len(nodes),) or eligible.dtype.kind != "b"
            or np.any(nodes < 0) or np.any(nodes >= len(protected))):
        raise ValueError("Expected valid local connectivity and boolean node/cell masks.")
    if type(rings) is not int or rings < 0:
        raise ValueError("Expected a nonnegative ring count.")
    keep = eligible & ~protected[nodes].any(axis=1)
    blocked = np.zeros_like(protected)
    for _ in range(rings):
        if not keep.any() or keep.all():
            break
        blocked[nodes[~keep].ravel()] = True
        smaller = keep & ~blocked[nodes].any(axis=1)
        if np.array_equal(smaller, keep):
            break
        keep = smaller
    return keep


def screen_regions(node_limits, cell_nodes, protected_nodes, dt):
    """Count spatial headroom at fixed mass; never select the actual time grid."""
    rows = []
    for ratio in (1.5, 2.):
        target = ratio * dt
        if not isfinite(target):
            break
        ready = node_limits >= target
        # Avoid a mesh traversal when the uniform mass plan is already tight.
        count = interior = 0
        if np.any(ready):
            eligible = ready[cell_nodes].all(axis=1)
            count = int(eligible.sum())
            interior = int(interior_cells(
                cell_nodes, protected_nodes=protected_nodes, eligible_cells=eligible
            ).sum())
        rows.append({"target_increment": target, "cells_with_row_headroom": count,
                     "interior_cells": interior})
    return {"cell_count": len(cell_nodes), "protected_nodes": int(protected_nodes.sum()),
            "buffer_rings": 1, "scope": "initial_fixed_mass_rows_only", "candidates": rows}
