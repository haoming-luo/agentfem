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


def quad8_shell_element():
    """Nodal S2 translation and axial rotation, three components each."""
    vector = basix.ufl.blocked_element(quad8_scalar_element(), shape=(3,))
    return basix.ufl.mixed_element([vector, vector])


def hex20_displacement_element():
    scalar = _edge_element(basix.CellType.hexahedron)
    return basix.ufl.blocked_element(scalar, shape=(3,))


def prism15_displacement_element():
    """Nodal wedge: P2(triangle) x P1 plus P1(triangle) times z²."""
    cell = basix.CellType.prism
    full = basix.create_element(basix.ElementFamily.P, cell, 2,
                                basix.LagrangeVariant.equispaced)
    x, M = full.x, full.M
    for i in range(len(x[2])):
        x[2][i] = np.empty((0, 3))
        M[2][i] = np.empty((0, 1, 0, 1))
    # Project onto Basix's orthonormal basis without assuming its ordering.
    points, weights = basix.make_quadrature(cell, 4)
    r, s, z = points.T
    modes = np.array([r**i*s**j*z**k for k in range(3)
                      for i in range(3) for j in range(3-i) if i+j+k <= 3])
    P = basix.tabulate_polynomials(basix.PolynomialType.legendre, cell, 2, points)
    coeffs = np.linalg.qr(((modes*weights) @ P.T).T)[0].T.copy()
    scalar = basix.ufl.custom_element(cell, (), coeffs, x, M, 0, full.map_type,
                                      full.sobolev_space, False, 1, 2)
    return basix.ufl.blocked_element(scalar, shape=(3,))
