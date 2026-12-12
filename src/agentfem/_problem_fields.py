# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared diagnostic fields recovered from discrete problems."""

from __future__ import annotations

from dolfinx import fem


def reaction_field(residual_form, solution, *, name: str):
    """Assemble an unconstrained residual into a field-shaped diagnostic."""

    return compiled_reaction_field(fem.form(residual_form), solution, name=name)


def compiled_reaction_field(form, solution, *, name: str):
    """Assemble an already compiled full residual, including constrained rows."""
    import dolfinx.fem.petsc as fem_petsc
    from petsc4py import PETSc

    residual = fem_petsc.assemble_vector(form)
    try:
        residual.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        reaction = fem.Function(solution.function_space, name=name)
        reaction.x.array[:residual.getLocalSize()] = residual.array_r
        reaction.x.scatter_forward()
        return reaction
    finally:
        residual.destroy()


__all__ = ()
