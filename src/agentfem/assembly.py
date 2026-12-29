# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Assembly helpers for standard finite-element workflows."""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem



def _assemble_newton_rhs(residual_form, tangent_form, bcs, solution, *, add_local=None):
    """Return the lifted negative residual and its norm; the caller owns the Vec.

    Native contact contributions must enter before lifting and reverse scatter.
    If any operation fails, no partially assembled vector escapes.
    """
    from petsc4py import PETSc
    import dolfinx.fem.petsc as fem_petsc
    residual = fem_petsc.assemble_vector(residual_form)
    try:
        if add_local is not None:
            add_local(residual)
        x0 = solution.x.petsc_vec
        fem_petsc.apply_lifting(residual, [tangent_form], [bcs], x0=[x0], alpha=-1.0)
        residual.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        residual.scale(-1.0)
        fem_petsc.set_bc(residual, bcs, x0=x0, alpha=1.0)
        return residual, float(residual.norm())
    except BaseException:
        residual.destroy()
        raise


def _cell_expression(expr, points):
    """Bind reference-cell samples through the same runtime policy as forms."""
    from dolfinx import has_petsc
    if not has_petsc:
        from .backends._compiled_forms import InstalledExpression
        return InstalledExpression(expr, points)
    return fem.Expression(expr, points)


def make_form(ufl_form):
    """Compile a UFL form for assembly."""

    from dolfinx import has_petsc
    if not has_petsc:
        from .backends._compiled_forms import bind, UnsupportedForm
        if not isinstance(ufl_form, ufl.Form):
            raise UnsupportedForm("Expected one integrated UFL form.")
        args = ufl_form.arguments()
        if args:
            space = args[0].ufl_function_space()
        elif ufl_form.coefficients():
            space = ufl_form.coefficients()[0].ufl_function_space()
        else:
            # A constant functional has only its integration mesh.
            from types import SimpleNamespace
            from dolfinx.mesh import Mesh
            domain = ufl.domain.extract_unique_domain(ufl_form)
            space = SimpleNamespace(mesh=Mesh(domain.ufl_cargo(), domain))
        return bind(ufl_form, space)[0]
    if isinstance(ufl_form, ufl.Form):
        ufl_form = _shared_exterior_domains(ufl_form)
    return fem.form(ufl_form)


def _shared_exterior_domains(form):
    """Give DOLFINx one exterior domain table without merging overlapping loads."""
    from dolfinx.fem.forms import get_integration_domains

    sides = [i for i in form.integrals() if i.integral_type() == "exterior_facet"]
    if len({id(i.subdomain_data()) for i in sides}) <= 1:
        return form
    domain, = form.ufl_domains()
    table = []
    replacements = {}
    for side in sides:
        tags, marker = side.subdomain_data(), side.subdomain_id()
        if marker == "everywhere":
            replacements[id(side)] = marker
            continue
        if (not isinstance(marker, int) or tags is None
                or getattr(tags, "topology", None) != domain.ufl_cargo().topology):
            raise ValueError("Expected individual exterior facet tags on the solution mesh.")
        # Local marker numbers can coincide across independent mesh.boundary calls.
        (_, entities), = get_integration_domains(fem.IntegralType.exterior_facet, tags, [marker])
        local_id = len(table) + 1
        table.append((local_id, entities))
        replacements[id(side)] = local_id
    return ufl.Form([
        i.reconstruct(subdomain_id=replacements[id(i)], subdomain_data=table)
        if id(i) in replacements else i for i in form.integrals()
    ])


def assemble_vector(form):
    """Assemble a vector and accumulate ghost contributions to owned entries."""

    from petsc4py import PETSc
    import dolfinx.fem.petsc as fem_petsc
    vector = fem_petsc.assemble_vector(form)
    vector.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    return vector


def assemble_cell_residual(space, cell_contributions):
    """Accumulate local-and-ghost cell contributions into a DG0 PETSc vector.

    ``cell_contributions`` must provide one scalar or value-shaped entry for
    every local and ghost cell. Contributions at ghost cells are reverse-
    scattered with addition to their owner, then forward-scattered so the
    returned ghosted vector has consistent owned and ghost entries.

    This adapter is intentionally restricted to discontinuous degree-zero
    spaces: their one block dof per cell makes the cell identity explicit.
    """

    from petsc4py import PETSc
    element = space.element
    basix_element = element.basix_element
    if int(basix_element.degree) != 0 or not bool(basix_element.discontinuous):
        raise ValueError("assemble_cell_residual requires a discontinuous DG0 space.")
    value_shape = tuple(int(value) for value in element.value_shape)
    block_size = int(space.dofmap.index_map_bs)
    expected_block_size = int(np.prod(value_shape, dtype=int)) if value_shape else 1
    if block_size != expected_block_size:
        raise ValueError("DG0 space block size does not match its value shape.")
    domain = space.mesh
    cell_map = domain.topology.index_map(domain.topology.dim)
    total_cells = int(cell_map.size_local + cell_map.num_ghosts)
    contributions = np.asarray(cell_contributions, dtype=float)
    expected_shape = (total_cells, *value_shape)
    if contributions.shape != expected_shape or not np.all(np.isfinite(contributions)):
        raise ValueError(
            f"cell_contributions must be finite with shape {expected_shape}."
        )
    flattened = contributions.reshape((total_cells, block_size))
    holder = fem.Function(space)
    vector = holder.x.petsc_vec.duplicate()
    with vector.localForm() as local:
        local.set(0.0)
        local_values = local.array
        for cell in range(total_cells):
            dofs = np.asarray(space.dofmap.cell_dofs(cell), dtype=np.int32)
            if dofs.shape != (1,):
                vector.destroy()
                raise RuntimeError("DG0 cell residual requires one block dof per cell.")
            start = int(dofs[0]) * block_size
            local_values[start : start + block_size] += flattened[cell]
    vector.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )
    vector.ghostUpdate(
        addv=PETSc.InsertMode.INSERT_VALUES,
        mode=PETSc.ScatterMode.FORWARD,
    )
    return vector


def assemble_matrix(form, bcs=None):
    """Assemble a matrix and apply optional strong Dirichlet BC structure."""

    import dolfinx.fem.petsc as fem_petsc
    matrix = fem_petsc.assemble_matrix(form, bcs=[] if bcs is None else bcs)
    matrix.assemble()
    return matrix


def assemble_lumped_operator(V, coefficient=1.0, measure=ufl.dx) -> np.ndarray:
    """Assemble a diagonal/lumped operator vector on ``V``.

    ``V`` is the DOLFINx function space that owns the degrees of freedom. The
    coefficient may be a Python scalar, ``fem.Constant``, ``fem.Function``, or
    any compatible UFL expression.
    """

    test_function = ufl.TestFunction(V)
    ones = fem.Function(V)
    ones.x.array[:] = 1.0
    lumped_form = fem.form(ufl.inner(coefficient * ones, test_function) * measure)
    lumped_vec = assemble_vector(lumped_form)
    lumped = lumped_vec.array.copy()
    lumped_vec.destroy()
    return lumped


def assemble_lumped_mass(V, density=1.0, measure=ufl.dx) -> np.ndarray:
    """Assemble a lumped mass vector for a scalar or vector space."""

    return assemble_lumped_operator(V, coefficient=density, measure=measure)


def inverse_diagonal(diagonal: np.ndarray, *, comm=None) -> np.ndarray:
    """Return the inverse of a finite, strictly positive diagonal.

    Explicit dynamics requires a physically admissible diagonal operator.
    Silently replacing zero or negative row sums with a zero inverse would
    freeze unsupported degrees of freedom and can make an invalid mass-lumped
    element appear to run.  Reject that combination at the operator boundary
    instead.
    """

    values = np.asarray(diagonal, dtype=float)
    if values.ndim != 1:
        raise ValueError("A diagonal operator must be a one-dimensional array.")
    local_non_finite = int(np.count_nonzero(~np.isfinite(values)))
    non_finite = (
        local_non_finite if comm is None else int(comm.allreduce(local_non_finite))
    )
    if non_finite:
        raise ValueError("A diagonal operator must contain only finite entries.")
    local_count = int(np.count_nonzero(values <= 0.0))
    local_minimum = float(np.min(values)) if values.size else float("inf")
    if comm is None:
        count = local_count
        minimum = local_minimum
    else:
        from mpi4py import MPI

        count = int(comm.allreduce(local_count, op=MPI.SUM))
        minimum = float(comm.allreduce(local_minimum, op=MPI.MIN))
    if count:
        raise ValueError(
            "Row-sum lumped mass contains non-positive entries "
            f"(count={count}, minimum={minimum:.6g}); this interpolation is not "
            "a valid explicit mass-lumped element. Use a reviewed positive "
            "mass-lumped element or another supported positive-mass explicit space."
        )
    return np.reciprocal(values)
