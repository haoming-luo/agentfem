# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Nodal S2 interpolation on quadrilateral and brick meshes."""

import basix.ufl
import numpy as np


def _edge_element(cell):
    """Keep the Basix serendipity polynomial space, use midpoint nodal DOFs."""
    basis = basix.create_element(basix.ElementFamily.serendipity, cell, 2)
    x, M = basis.x, basis.M
    vertices = basix.cell.geometry(cell)
    for i, edge in enumerate(basix.cell.topology(cell)[1]):
        x[1][i] = vertices[edge].mean(axis=0, keepdims=True)
        M[1][i] = np.ones((1, 1, 1, 1))
    return basix.ufl.custom_element(
        cell, (), basis.wcoeffs, x, M, 0, basis.map_type, basis.sobolev_space,
        False, basis.embedded_subdegree, basis.embedded_superdegree,
    )


def quad8_scalar_element():
    return _edge_element(basix.CellType.quadrilateral)


def quad8_displacement_element():
    return basix.ufl.blocked_element(quad8_scalar_element(), shape=(2,))


def hex20_moments():
    """The same S2 polynomial space in Basix's standard edge-moment basis."""
    return basix.ufl.element("serendipity", "hexahedron", 2, shape=(3,))


def hex20_displacement_element():
    scalar = _edge_element(basix.CellType.hexahedron)
    return basix.ufl.blocked_element(scalar, shape=(3,))
