# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Point-value layout shared by solved fields and full-space mode columns."""

import numpy as np
import ufl
from dolfinx import fem

from .fields import unwrap


def nodal_arrays(field, *, modes=None):
    function = unwrap(field)
    if not isinstance(function, fem.Function):
        raise TypeError("Supply a live finite-element field or function.")
    space = function.function_space
    values = function.x.array
    if modes is not None:
        if space.mesh.comm.size != 1 or len(modes) != len(values):
            raise ValueError("Modes must span the full serial parent space of the field.")
        values = modes

    # A subfunction shares the parent's coefficient vector; a reshape alone
    # would silently mix, for example, shell translations and rotations.
    if space.component():
        space, parent = space.collapse()
        # DOLFINx also returns a one-entry list of maps on single-cell-type meshes.
        if len(space.mesh.geometry.cmaps) != 1:
            raise ValueError("Nodal subfields require one cell type.")
        values = values[np.asarray(parent).ravel()]
    width = space.dofmap.index_map_bs
    shape = function.ufl_shape
    if (
        len(shape) > 1
        or width != (shape[0] if shape else 1)
        or space.ufl_element().sobolev_space != ufl.H1
        or not space.element.interpolation_ident
    ):
        raise ValueError("Select a continuous nodal scalar or blocked vector field.")
    owned = space.dofmap.index_map.size_local
    points = space.tabulate_dof_coordinates()[:owned, : space.mesh.geometry.dim]
    data = values[: owned * width].reshape(owned, width, *values.shape[1:])
    return points.copy(), data.copy()
