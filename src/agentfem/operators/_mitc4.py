# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Internal four-node elastic shell on planar bilinear facets."""

import numpy as np
import ufl
from mpi4py import MPI


def check_space(domain, trial, test):
    mesh = domain.ufl_cargo()
    if (domain.ufl_cell().cellname != "quadrilateral" or mesh.geometry.dim != 3
            or len(mesh.geometry.dofmaps) != 1
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("MITC4 needs quadrilateral surface cells embedded in 3D.")
    for arg in (trial, test):
        fields = arg.ufl_function_space().ufl_element().sub_elements
        if len(fields) != 2 or any(
            child.family_name != "P" or child.discontinuous
            or child.embedded_superdegree != 1 or child.reference_value_shape != (3,)
            for child in fields
        ):
            raise ValueError("MITC4 needs two continuous vector Q1 fields.")

    # Basix tensor order 00,10,01,11. A bilinear map's signed area
    # Jacobian is affine, so four corner checks suffice on a planar cell.
    owned = mesh.topology.index_map(2).size_local
    x = mesh.geometry.x[mesh.geometry.dofmaps[0][:owned]]
    a, b = x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]
    c, d = x[:, 3]-x[:, 2], x[:, 3]-x[:, 1]
    normals = np.stack([np.cross(i, j) for i in (a, c) for j in (b, d)], axis=1)
    area = np.linalg.norm(normals, axis=2)
    scale = np.max(np.linalg.norm([a, b, c, d], axis=2), axis=0)
    tol = 256*np.finfo(x.dtype).eps
    valid = (np.isfinite(normals).all() and np.all(area > tol*scale[:, None]**2)
             and np.all(np.sum(normals*normals[:, :1], axis=2) > 0)
             and np.all(abs(np.sum(normals[:, 0]*c, axis=1)) <= tol*area[:, 0]*scale))
    if not mesh.comm.allreduce(bool(valid), op=MPI.LAND):
        raise ValueError("MITC4 requires planar, convex, nondegenerate quadrilaterals.")


def reference_coordinates(mesh):
    """FFCx 0.11 cannot tabulate CellCoordinate; DG1 represents it exactly."""
    from dolfinx import fem

    space = fem.functionspace(mesh, ("DG", 1, (2,)))
    xi = fem.Function(space, name="reference_coordinates")
    xi.x.array.reshape(-1, 2)[space.dofmap.list] = space.element.interpolation_points
    return xi


def tied_shear(domain, u, rotation, normal, xi):
    """Interpolate covariant shears at opposite edge midpoints on [0,1]^2."""
    J = ufl.Jacobian(domain)
    du, dr = ufl.grad(u)*J, ufl.grad(rotation)*J
    components = []
    for i, j in ((0, 1), (1, 0)):
        # du/dxi_i is already linear in xi_j. The midpoint rotation and
        # edge tangent are both linear in xi_j: interpolate their product,
        # not their factors, to preserve pure bending on trapezoids.
        shift = .5-xi[i]
        mid = rotation + shift*dr[:, i]
        slope = dr[:, j] + shift*(ufl.grad(dr[:, i])*J[:, j])
        twist = ufl.grad(J[:, i])*J[:, j]
        value = ufl.dot(du[:, i], normal) + ufl.dot(ufl.cross(mid, normal), J[:, i])
        components.append(value + xi[j]*(1-xi[j])*ufl.dot(ufl.cross(slope, normal), twist))
    return ufl.JacobianInverse(domain).T * ufl.as_vector(components)
