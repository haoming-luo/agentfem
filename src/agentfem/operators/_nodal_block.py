# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Real scalar diffusion, reaction and source on quadratic nodal blocks."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..elements._edge_quadratic import tabulation
from ..mesh._quadratic import _LAYOUT, _connectivity, _coordinates


@dataclass(frozen=True, eq=False)
class ScalarNodalBlock:
    kind: str
    cells: np.ndarray
    nodes: np.ndarray
    coordinates: np.ndarray
    matrix: object
    rhs: np.ndarray | None

    def assemble_matrix(self):
        return self.matrix

    def assemble_vector(self):
        return self.rhs


def _coefficient(value, name):
    if value is None:
        return 0.
    raw = np.asarray(value)
    if (np.ma.isMaskedArray(value) or raw.ndim or raw.dtype.kind not in "iuf"
            or not np.isfinite(raw) or raw < 0.):
        raise ValueError(f"Expected a finite nonnegative scalar {name}.")
    return float(raw)


def _volume(j):
    det = np.linalg.det(j)
    scale = np.linalg.norm(j, axis=(-1, -2))
    if not np.isfinite(det).all() or np.any(det <= 64*np.finfo(float).eps*scale**j.shape[-1]):
        raise ValueError("Non-positive or singular cell Jacobian at a corner or quadrature point.")
    return det


def scalar_nodal_block(cell_type, cells, *, coordinates, conductivity=None,
                       reaction=None, source=None, quadrature_degree=6):
    """Build a quadratic scalar block for problems.solve_nodal_blocks (serial).

    Use zero-based VTK connectivity from mesh.quadratic_nodes. Conductivity
    multiplies grad(u)·grad(v); reaction multiplies u*v. Source is a scalar
    or a nodal vector in common input order. On a boundary mesh pass
    reaction=h and source=h*ambient for a film, or source=inward_flux.
    Coordinates are straight-edge nodes, not a curved-geometry import.
    """
    from mpi4py import MPI
    from scipy.sparse import coo_matrix

    if MPI.COMM_WORLD.size != 1:
        raise ValueError("Quadratic nodal blocks require a serial run.")
    if (not isinstance(quadrature_degree, Integral) or isinstance(quadrature_degree, bool)
            or not 4 <= quadrature_degree <= 12):
        raise ValueError("Use an integer quadrature degree from 4 to 12.")
    k = _coefficient(conductivity, "conductivity")
    h = _coefficient(reaction, "reaction")
    if not (k or h) and source is None:
        raise ValueError("An empty block contributes no equation.")
    xyz = _coordinates(coordinates)
    ids = _connectivity(cell_type, cells, len(xyz), quadratic=True)
    cell, vertices, edges = _LAYOUT[cell_type]
    nodes, mapping = np.unique(ids.ravel(), return_inverse=True)
    mapping = mapping.reshape(ids.shape)
    if source is not None:
        q = np.asarray(source)
        if (np.ma.isMaskedArray(source) or q.shape not in ((), (len(xyz),))
                or q.dtype.kind not in "iuf" or not np.isfinite(q).all()):
            raise ValueError("Use a finite scalar or one source value per input node.")
        q = np.broadcast_to(q, (len(xyz),))
    weights, N, D, corners_D = tabulation(cell, vertices, edges, int(quadrature_degree))
    if xyz.shape[1] < D.shape[-1]:
        raise ValueError("Volume elements require 3D coordinates.")

    local = np.empty((*ids.shape, ids.shape[1])) if k or h else None
    rhs = np.zeros(len(nodes)) if source is not None else None
    # Bound the working set for the Jacobian and gradient stacks.
    for start in range(0, len(ids), 256):
        rows = slice(start, start+256)
        part = ids[rows]
        X = xyz[part]
        corners = X[:, :len(vertices)]
        mids = corners[:, edges].mean(axis=2)
        if not np.allclose(X[:, len(vertices):], mids, rtol=0.,
                           atol=64*np.spacing(max(1., np.abs(X).max()))):
            raise ValueError("Each edge node must be its midpoint in VTK order.")
        relative = X-X[:, :1]
        corner_J = np.einsum("cik,qia->cqka", relative, corners_D)
        J = np.einsum("cik,qia->cqka", relative, D)
        surface = J.shape[-1] != J.shape[-2]
        if surface:
            # A Gram determinant alone would hide a fold in a bilinear face.
            normals = np.cross(corner_J[..., 0], corner_J[..., 1])
            if np.any(np.einsum("cik,ck->ci", normals, normals.mean(axis=1)) <= 0.):
                raise ValueError("Folded or degenerate face: inconsistent corner normals.")
            _volume(corner_J.swapaxes(-2, -1) @ corner_J)
        else:
            _volume(corner_J)
        jac = J.swapaxes(-2, -1) @ J if surface else J
        det = _volume(jac)
        dw = (np.sqrt(det) if surface else det)*weights
        if k:
            grad = D @ np.linalg.inv(jac)
            if surface:
                grad = grad @ J.swapaxes(-2, -1)
            local[rows] = k*np.einsum("cqia,cqja,cq->cij", grad, grad, dw, optimize=True)
        if h or rhs is not None:
            mass = N.T @ (dw[:, :, None]*N)
            if h:
                if k:
                    local[rows] += h*mass
                else:
                    local[rows] = h*mass
            if rhs is not None:
                np.add.at(rhs, mapping[rows], np.einsum("cij,cj->ci", mass, q[part]))

    matrix = None
    if local is not None:
        width = ids.shape[1]
        row = np.repeat(mapping, width, axis=1)
        col = np.tile(mapping, (1, width))
        matrix = coo_matrix((local.ravel(), (row.ravel(), col.ravel())),
                            shape=(len(nodes), len(nodes))).tocsr()
    connectivity, positions = ids.copy(), xyz[nodes]
    for a in (connectivity, nodes, positions):
        a.flags.writeable = False
    return ScalarNodalBlock(cell_type, connectivity, nodes, positions, matrix, rhs)
