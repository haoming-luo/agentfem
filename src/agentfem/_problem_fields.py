# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared diagnostic fields recovered from discrete problems."""

from __future__ import annotations

from dolfinx import fem


def reaction_field(residual_form, solution, *, name: str):
    """Assemble an unconstrained residual into a field-shaped diagnostic."""

    from dolfinx import has_petsc
    if has_petsc:
        from .assembly import make_form
        form = make_form(residual_form)
    else:
        from .backends._serial_linear import _terms
        form = _terms(residual_form, solution.function_space)
    return compiled_reaction_field(form, solution, name=name)


def compiled_reaction_field(form, solution, *, name: str):
    """Assemble an already compiled full residual, including constrained rows."""
    from dolfinx import has_petsc
    if not has_petsc:
        from .backends._serial_linear import _assemble
        reaction = fem.Function(solution.function_space, name=name)
        reaction.x.array[:] = _assemble(form)
        return reaction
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
