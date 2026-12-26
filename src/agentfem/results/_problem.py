# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private result assembly for directly solved discrete problems."""

from __future__ import annotations

from .core import from_solution


def from_linear_variational_problem(problem, solution, *, name: str):
    """Build the result of a direct linear variational solve."""

    return from_solution(
        solution,
        name=name,
        metadata={"solve": problem.last_solve_info.as_dict()},
    )


def from_linear_system_problem(problem, solution, *, name: str):
    """Build the result of a direct engineering-operator solve."""

    from ..fields import _MixedScalars
    if isinstance(problem.unknown, _MixedScalars):
        from .core import SimulationResult
        result = SimulationResult(name=name, metadata={"problem": problem.summary()})
        for key, field in problem.unknown.snapshots().items():
            result.add_field(key, field, processing={
                "method": "primary_finite_element_solution", "representation": "finite_element_dofs",
                "postprocessed": False})
        return result

    return from_solution(
        solution,
        name=name,
        metadata={"problem": problem.summary()},
    )


def from_nonlinear_variational_problem(problem, solution):
    """Build the result of a direct nonlinear variational solve."""

    return from_solution(
        solution,
        name=problem.name,
        metadata={
            "problem": problem.summary(),
            "solve": problem.last_solve_info.as_dict(),
        },
    )


__all__ = ()
