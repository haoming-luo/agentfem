# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Nodal S2 interpolation on quadrilateral or brick meshes, independent of geometry."""

import basix.ufl
import numpy as np


def quad8_displacement_element():
    """Keep the Basix serendipity polynomial space, use midpoint displacement DOFs."""
    return _nodal_s2(basix.CellType.quadrilateral, 2)


def hex20_displacement_element():
    return _nodal_s2(basix.CellType.hexahedron, 3)


def _nodal_s2(cell, components):
    basis = basix.create_element(basix.ElementFamily.serendipity, cell, 2)
    x, M = basis.x, basis.M
    vertices = basix.cell.geometry(cell)
    for i, edge in enumerate(basix.cell.topology(cell)[1]):
        x[1][i] = vertices[edge].mean(axis=0, keepdims=True)
        M[1][i] = np.ones((1, 1, 1, 1))
    scalar = basix.ufl.custom_element(
        cell, (), basis.wcoeffs, x, M, 0, basis.map_type, basis.sobolev_space,
        False, basis.embedded_subdegree, basis.embedded_superdegree,
    )
    return basix.ufl.blocked_element(scalar, shape=(components,))
