# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""FEniCSx/DOLFINx lowering adapter."""

from __future__ import annotations

from functools import cached_property

from .base import BackendAdapter, BackendDescriptor


class FEniCSxBackend(BackendAdapter):
    """Current production backend for AgentFEM operator forms."""

    @cached_property
    def descriptor(self) -> BackendDescriptor:
        try:
            import dolfinx

            version = getattr(dolfinx, "__version__", "unknown")
        except ImportError:
            version = "unavailable"
        if version != "unavailable" and not dolfinx.has_petsc:
            from ._compiled_forms import SCOPES, probe

            try:
                probe(load=False)
            except (ImportError, OSError, RuntimeError, KeyError, ValueError) as exc:
                return BackendDescriptor("fenicsx", str(version), (), status="unavailable", notes=str(exc))
            return BackendDescriptor(
                "fenicsx", str(version), (*SCOPES, "xdmf_output"),
                notes="Installed serial forms, SciPy sparse LU by default, optional sequential MUMPS. No PETSc or JIT.",
            )
        return BackendDescriptor(
            name="fenicsx",
            version=str(version),
            capabilities=() if version == "unavailable" else (
                "ufl_form_compilation",
                "matrix_assembly",
                "vector_assembly",
                "petsc_linear_solve",
                "mpi_distributed_mesh",
                "xdmf_output",
            ),
            status="available" if version != "unavailable" else "unavailable",
            notes=(
                "Primary AgentFEM execution backend. The adapter boundary is "
                "experimental; full backend-neutral lowering is not claimed."
            ),
        )

    def compile_form(self, expression):
        from agentfem import assembly

        return assembly.make_form(expression)

    def assemble_matrix(self, expression, *, bcs=None):
        from dolfinx import has_petsc
        if not has_petsc:
            from ._serial_linear import assembled_matrix, UnsupportedForm
            if bcs:
                raise UnsupportedForm("Apply constraints through the prepared linear problem.")
            return assembled_matrix(expression)
        from agentfem import assembly

        return assembly.assemble_matrix(self.compile_form(expression), bcs=bcs)

    def assemble_vector(self, expression):
        from dolfinx import has_petsc
        if not has_petsc:
            from ._serial_linear import assembled_load
            return assembled_load(expression)
        from agentfem import assembly

        return assembly.assemble_vector(self.compile_form(expression))


__all__ = ["FEniCSxBackend"]
