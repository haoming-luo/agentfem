# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""PETSc row insertion shared by independently integrated contact laws.

This layer owns no geometry, quadrature, contact State or evidence.  The
caller supplies the already certified nodal residual and COO tangent, and
the owning Procedure still performs material/contact assembly before BC
lifting or MPC reduction.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np


def add_contact_nodal_residual(vector, nodal_residual, *, include_ghosts=False) -> None:
    """Add 3D contact rows, optionally including the PETSc ghost buffer.

    The owning Procedure coordinates errors and performs one reverse ADD
    after all bulk/contact contributions; this function never scatters.
    """

    raw = np.asarray(nodal_residual)
    if raw.dtype.kind not in "fiu":
        raise ValueError("Contact residual needs real finite scalar values.")
    values = np.asarray(raw, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != 3
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("Contact residual does not match finite PETSc local rows.")
    with vector.localForm() if include_ghosts else nullcontext(vector) as local:
        if local.array.shape != (values.size,):
            raise ValueError("Contact residual does not match finite PETSc local rows.")
        local.array[:] += values.reshape(-1)


def add_contact_coo_tangent(
    matrix,
    rows,
    columns,
    values,
    *,
    constrained_dofs=(),
    local_to_global=None,
) -> None:
    """Add free-row/column COO values to a bulk matrix.

    Full entries must remain available to the owning Procedure for strong-BC
    lifting before this filtered insertion.  Neither this routine nor the
    contact law may replace prescribed rows or silently change MPC reduction.

    An explicit scalar local-to-global map enables distributed insertion.
    Every rank must call this path, including ranks with no contact entries.
    The caller integrates owned facets only and supplies local constrained
    identities including ghosts. This primitive alone does not admit an MPI
    contact Procedure or perform its force/work/state reductions.
    """

    from petsc4py import PETSc

    if local_to_global is None:
        if matrix.getLocalSize() != matrix.getSize():
            raise ValueError("Contact tangent needs finite serial COO matrix entries.")
        prepared = _prepare_contact_coo(
            rows, columns, values, matrix.getSize(), constrained_dofs,
        )
        if prepared is None:
            return
    else:
        # All ranks decide before the first collective PETSc mutation. A bad
        # local row on one rank must not leave another waiting in MatAssembly.
        from .._mpi_collectives import object_allgather

        comm = matrix.getComm().tompi4py()
        problem = None
        prepared = None
        try:
            prepared = _prepare_contact_coo(
                rows, columns, values, matrix.getSize(), constrained_dofs,
                local_to_global=local_to_global,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
        problems = object_allgather(comm, problem)
        if any(item is not None for item in problems):
            rank = next(i for i, item in enumerate(problems) if item is not None)
            raise ValueError(f"Contact tangent rank {rank}: {problems[rank]}")
    matrix.assemble(PETSc.Mat.AssemblyType.FLUSH)
    if prepared is None:
        return
    row_offsets, distinct_columns, summed, rowmap = prepared
    matrix.setValuesIJV(
        row_offsets.astype(PETSc.IntType),
        distinct_columns.astype(PETSc.IntType),
        summed,
        rowmap=rowmap.astype(PETSc.IntType),
        addv=PETSc.InsertMode.ADD_VALUES,
    )


def _prepare_contact_coo(rows, columns, values, size, constrained_dofs,
                         *, local_to_global=None):
    """Validate/filter/coalesce without modifying caller-owned PETSc state."""

    raw_rows = np.asarray(rows)
    raw_columns = np.asarray(columns)
    raw_constrained = np.asarray(constrained_dofs)
    raw_entries = np.asarray(values)
    if raw_entries.dtype.kind not in "fiu":
        raise ValueError("Contact tangent needs real finite scalar values.")
    if (
        raw_rows.dtype.kind not in "iu"
        or raw_columns.dtype.kind not in "iu"
        or (raw_constrained.size and raw_constrained.dtype.kind not in "iu")
    ):
        raise ValueError(
            "Contact matrix row and constraint identities must be integers."
        )
    row_ids = np.asarray(raw_rows, dtype=np.int64)
    column_ids = np.asarray(raw_columns, dtype=np.int64)
    entries = np.asarray(raw_entries, dtype=float)
    mapping = None
    bound = size[0]
    if local_to_global is not None:
        mapping = np.asarray(local_to_global)
        if (mapping.ndim != 1 or mapping.dtype.kind not in "iu"
                or np.any(mapping < 0) or np.any(mapping >= size[0])
                or np.unique(mapping).size != mapping.size):
            raise ValueError("Contact tangent needs unique valid scalar global identities.")
        bound = len(mapping)
    if (
        row_ids.ndim != 1
        or row_ids.shape != column_ids.shape
        or row_ids.shape != entries.shape
        or size[0] != size[1]
        or np.any(row_ids < 0)
        or np.any(column_ids < 0)
        or np.any(row_ids >= bound)
        or np.any(column_ids >= bound)
        or not np.all(np.isfinite(entries))
    ):
        raise ValueError("Contact tangent needs finite serial COO matrix entries.")
    selected = np.asarray(raw_constrained, dtype=np.int64).reshape(-1)
    if np.any(selected < 0) or np.any(selected >= bound):
        raise ValueError("Constrained contact DOFs must address the tangent matrix.")
    if not len(row_ids):
        return
    if len(selected):
        free = ~np.isin(row_ids, selected) & ~np.isin(column_ids, selected)
        row_ids, column_ids, entries = (
            row_ids[free],
            column_ids[free],
            entries[free],
        )
    if not len(row_ids):
        return
    if mapping is not None:
        row_ids, column_ids = mapping[row_ids], mapping[column_ids]
    order = np.lexsort((column_ids, row_ids))
    row_ids, column_ids, entries = (
        row_ids[order],
        column_ids[order],
        entries[order],
    )
    # Merge equal (row, column) entries in the same stable lexicographic order
    # as the former per-row bincount. A single compressed-row insertion removes
    # Python/PETSc crossings per contact row without caching a projection,
    # changing the contact law, or requiring SciPy as a new core dependency.
    first = np.r_[True, (np.diff(row_ids) != 0) | (np.diff(column_ids) != 0)]
    groups = np.cumsum(first) - 1
    summed = np.bincount(groups, weights=entries)
    # Individually finite contributions can overflow when duplicates merge.
    # Reject before flushing or inserting into the caller-owned bulk matrix.
    if not np.all(np.isfinite(summed)):
        raise ValueError("Contact tangent duplicate accumulation produced nonfinite entries.")
    distinct_rows, distinct_columns = row_ids[first], column_ids[first]
    row_offsets = np.r_[0, np.flatnonzero(np.diff(distinct_rows)) + 1, len(distinct_rows)]
    return row_offsets, distinct_columns, summed, distinct_rows[row_offsets[:-1]]
