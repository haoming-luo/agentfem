# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Isoparametric planar polygons. Vertex DOFs, no interior triangulation DOFs."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=32)
def _rule(n, degree):
    """Rational Wachspress coordinates on a regular parent; integrate in sectors."""
    from ..elements import reference_quadrature

    if not 2 <= degree <= 12:
        raise ValueError("Select a sector quadrature degree from 2 to 12.")
    p, weights = reference_quadrature("triangle", {"quadrature_degree": degree})
    if np.any(weights <= 0) or np.any(p <= 0) or np.any(p.sum(axis=1) >= 1):
        raise ValueError("Use a positive interior rule for polygon integration.")
    angle = np.arange(n)*(2*np.pi/n)
    vertices = np.column_stack((np.cos(angle), np.sin(angle)))
    ends = np.roll(vertices, -1, axis=0)
    x = (p[:, 0, None]*vertices[:, None]+p[:, 1, None]*ends[:, None]).reshape(-1, 2)
    # At vertex i the two adjacent side functions are i-1 and i.
    normals = (vertices+ends)/(1+np.cos(2*np.pi/n))
    distance = 1-x@normals.T
    r = 1/distance
    w = r*np.roll(r, 1, axis=1)
    N = w/w.sum(axis=1, keepdims=True)
    grad_log = r[:, :, None]*normals
    grad_log += np.roll(grad_log, 1, axis=1)
    grad = N[:, :, None]*(grad_log-np.sum(
        N[:, :, None]*grad_log, axis=1, keepdims=True))
    return N, grad, np.tile(weights, n)*np.sin(2*np.pi/n)


def _kinematics(xy, degree):
    """Return physical sites, weights and engineering-strain matrices."""
    N, G, weights = _rule(len(xy), degree)
    local = xy-xy.mean(axis=0)
    J = local.T @ G
    jac = np.linalg.det(J)
    if not np.all(np.isfinite(jac) & (jac > 0)):
        raise ValueError("Invalid polygon mapping at an integration point.")
    dA = weights*jac
    grad = G @ np.linalg.inv(J)
    # Enforce the exact boundary integral of each gradient. Linear traces
    # give half of each adjacent edge normal, weighted by edge length.
    chord = np.roll(local, -1, axis=0)-np.roll(local, 1, axis=0)
    flux = np.column_stack((chord[:, 1], -chord[:, 0]))/2
    area = np.sum(local*flux)/2
    dA *= area/dA.sum()
    grad += (flux-np.einsum("q,qij->ij", dA, grad))/area
    B = np.zeros((len(dA), 3, 2*len(xy)))
    B[:, 0, ::2] = B[:, 2, 1::2] = grad[:, :, 0]
    B[:, 1, 1::2] = B[:, 2, ::2] = grad[:, :, 1]
    return N@xy, dA, B


class PolygonStiffness:
    """Real, constant isotropic, unit-thickness planar elasticity."""

    def __init__(self, grid, material, study, nodes, degree):
        from ..materials import ElasticIsotropicProperties

        if type(material) is not ElasticIsotropicProperties:
            raise TypeError("Use homogeneous isotropic elasticity for polygon cells.")
        mu, lam = material.mu, material.lambda_
        if study.assumption == "plane_stress":
            lam = 2*mu*material.poisson/(1-material.poisson)
        self.C = np.array([[2*mu+lam, lam, 0.], [lam, 2*mu+lam, 0.], [0., 0., mu]])
        self.grid = grid
        self.index = np.argsort(nodes)
        if type(degree) is not int:
            raise ValueError("Use an integer sector quadrature degree.")
        for n in grid.cells:
            _rule(n, degree)
        self.degree = degree

    def _blocks(self):
        for cells in self.grid.cells.values():
            for row in cells:
                xy = self.grid.coordinates[row]
                dofs = (2*self.index[row, None]+np.arange(2)).ravel()
                yield xy, dofs

    def assemble_matrix(self):
        from scipy.sparse import coo_matrix

        indices, data = [], []
        for xy, dofs in self._blocks():
            _, weights, B = _kinematics(xy, self.degree)
            K = B.transpose(0, 2, 1) @ (self.C @ B)
            indices.append(np.array([np.repeat(dofs, len(dofs)), np.tile(dofs, len(dofs))]))
            data.append(np.einsum("q,qij->ij", weights, K).ravel())
        size = 2*len(self.index)
        return coo_matrix((np.concatenate(data), tuple(np.hstack(indices))), shape=(size, size))

    def stress(self, u, *, at=None):
        """Return (x, [xx,yy,xy]) or mean incident linear stress traces at a vertex."""
        nodes = self.grid.coordinates
        if at is not None:
            point = np.asarray(at, dtype=float)
            if point.shape != (2,):
                raise ValueError("Specify a planar point.")
            match = np.linalg.norm(nodes-point, axis=1) <= 1.e-10
            if np.count_nonzero(match) != 1:
                raise ValueError("Specify a unique polygon vertex.")
            point = nodes[match][0]
        sites, values = [], []
        for xy, dofs in self._blocks():
            if at is not None and not np.any(np.all(xy == point, axis=1)):
                continue
            x, weights, B = _kinematics(xy, self.degree)
            stress = (self.C @ B) @ u.value.x.array[dofs]
            if at is None:
                sites.append(x)
                values.append(stress)
            else:
                # Weighted affine least squares, centered at the requested vertex.
                W = np.sqrt(weights[:, None])
                X = np.column_stack((np.ones(len(x)), (x-point)/np.sqrt(weights.sum())))
                fit, _, rank, _ = np.linalg.lstsq(W*X, W*stress, rcond=None)
                if rank != 3:
                    raise ValueError("Singular polygon stress fit.")
                values.append(fit[0])
        if at is not None:
            return np.mean(values, axis=0)
        return np.vstack(sites), np.vstack(values)
