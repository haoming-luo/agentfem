# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Same owned entries for PETSc dual vectors and serial NumPy loads."""

import numpy as np


def owned(vector):
    return vector if isinstance(vector, np.ndarray) else vector.array


def release(vector):
    if not isinstance(vector, np.ndarray):
        vector.destroy()


def accumulate(result, factor, source):
    if isinstance(result, np.ndarray):
        if not isinstance(source, np.ndarray) or result.shape != source.shape:
            raise ValueError("Incompatible serial force vectors.")
        result += factor * source
    else:
        result.axpy(factor, source)


def assemble(field, fill, *, label, additive=True):
    """Fill local entries once. Only cell contributions need reverse addition."""
    from dolfinx import has_petsc
    from ..provenance import collective_call

    comm = field.function_space.mesh.comm
    if not has_petsc:
        if comm.size != 1:
            from ._compiled_forms import UnsupportedForm
            raise UnsupportedForm("Explicit serial assembly requires one rank.")
        values = np.zeros_like(field.x.array)
        fill(values)
        return values

    from petsc4py import PETSc
    vector = field.x.petsc_vec.duplicate()
    try:
        def local():
            with vector.localForm() as view:
                view.set(0)
                fill(view.array)
        if comm.size > 1:
            collective_call(local, comm=comm, label=label)
        else:
            local()
        if additive:
            vector.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        else:
            vector.ghostUpdate(addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
        return vector
    except BaseException:
        vector.destroy()
        raise
