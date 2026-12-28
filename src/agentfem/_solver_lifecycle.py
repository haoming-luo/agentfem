# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Minimal internal contract for retained numerical solve allocations."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable


SolveValue = TypeVar("SolveValue", covariant=True)


@runtime_checkable
class PreparedSolve(Protocol[SolveValue]):
    """One reusable numerical allocation with an explicit terminal lifetime."""

    @property
    def closed(self) -> bool:
        """Whether owned backend resources have been released."""

        ...

    def solve(self) -> SolveValue:
        """Execute one solve while the allocation is open."""

        ...

    def summary(self) -> dict[str, object]:
        """Return evidence that remains readable after close."""

        ...

    def close(self) -> None:
        """Release owned resources exactly once."""

        ...

    def __enter__(self) -> "PreparedSolve[SolveValue]":
        """Enter the explicit ownership scope while the allocation is open."""

        ...

    def __exit__(self, exc_type, exc, traceback) -> bool:
        """Close the allocation on every terminal path."""

        ...


def _solve_refreshed(problem, plan):
    """Reassemble every increment. Only the checked sparse plan may outlive it."""
    from .backends import _cudss

    linear = getattr(problem, "problem", problem)
    if (not _cudss.uses_cuda(getattr(linear, "solver_options", None))
            or getattr(linear, "mpc_constraint", None) is not None
            or not hasattr(linear, "_prepare_serial")):
        if plan is not None:
            plan.close()
        problem.solve()
        return None
    if plan is None:
        plan = _cudss.CudaFactor()
    try:
        with linear._prepare_serial(plan) as prepared:
            linear.solve_prepared(prepared)
        return plan
    except BaseException:
        plan.close()
        raise


__all__ = ["PreparedSolve"]
