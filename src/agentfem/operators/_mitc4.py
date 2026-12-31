# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Internal four-node elastic shell on bilinear facets."""

import numpy as np
import ufl
from mpi4py import MPI


def _consistent_sides(mesh):
    """Both cells must traverse a common edge in opposite directions."""
    from dolfinx import la

    topology = mesh.topology
    topology.create_connectivity(2, 1)
    length = 4*topology.index_map(2).size_local
    edges = topology.connectivity(2, 1).array[:length]
    vertices = topology.index_map(0).local_to_global(
        topology.connectivity(2, 0).array[:length]).reshape(-1, 4)
    # Basix quad facets: 01, 02, 13, 23. Traverse the perimeter 0132.
    forward = vertices[:, [0, 2, 1, 3]] < vertices[:, [1, 0, 3, 2]]
    # Send two counts to each edge owner. No global mesh or ghost cells
    # are needed; a repeated direction also catches nonmanifold edges.
    edge_map = topology.index_map(1)
    counts = la.vector(edge_map, bs=2, dtype=np.int32)
    counts.array[:] = np.bincount(2*edges+forward.ravel(), minlength=counts.array.size)
    counts.scatter_reverse(la.InsertMode.add)
    return np.all(counts.array[:2*edge_map.size_local] <= 1)


def check_space(domain, trial, test, *, allow_warp=False, q8=False):
    mesh = domain.ufl_cargo()
    if (domain.ufl_cell().cellname != "quadrilateral" or mesh.geometry.dim != 3
            or len(mesh.geometry.dofmaps) != 1
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("MITC4 needs quadrilateral surface cells embedded in 3D.")
    for arg in (trial, test):
        if q8:
            from ..elements._quad8 import quad8_shell_element
            if arg.ufl_function_space().ufl_element() != quad8_shell_element():
                raise ValueError("Q8 requires two nodal serendipity vector fields.")
            continue
        fields = arg.ufl_function_space().ufl_element().sub_elements
        if len(fields) != 2 or any(
            child.family_name != "P" or child.discontinuous
            or child.embedded_superdegree != 1 or child.reference_value_shape != (3,)
            for child in fields
        ):
            raise ValueError("MITC4 needs two continuous vector Q1 fields.")

    # Basix tensor order 00,10,01,11. The area vector is affine; require
    # positive signed area in projection onto the centre tangent plane.
    owned = mesh.topology.index_map(2).size_local
    x = mesh.geometry.x[mesh.geometry.dofmaps[0][:owned]]
    a, b = x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]
    c, d = x[:, 3]-x[:, 2], x[:, 3]-x[:, 1]
    normals = np.stack([np.cross(i, j) for i in (a, c) for j in (b, d)], axis=1)
    area = np.linalg.norm(normals, axis=2)
    scale = np.max(np.linalg.norm([a, b, c, d], axis=2), axis=0)
    tol = 256*np.finfo(x.dtype).eps
    centre = normals.mean(axis=1, keepdims=True)
    signed = np.sum(normals*centre, axis=2)
    valid = (np.isfinite(normals).all() and np.all(
        signed > tol*scale[:, None]**2*np.linalg.norm(centre, axis=2)))
    warped = np.any(abs(np.sum(normals[:, 0]*c, axis=1)) > tol*area[:, 0]*scale)
    # Ranks without warped cells must compile the same form as all others.
    local = int(warped) if valid else 2
    status = mesh.comm.allreduce(local if _consistent_sides(mesh) else 3, op=MPI.MAX)
    if status == 3:
        raise ValueError("MITC4 needs consistent element winding across manifold edges.")
    if status == 2 or (status and not allow_warp):
        geometry = "" if allow_warp else "planar, "
        kind = "Q8" if q8 else "MITC4"
        raise ValueError(f"{kind} requires {geometry}convex, nondegenerate quadrilaterals.")
    return bool(status)


def reference_coordinates(mesh):
    """FFCx 0.11 cannot tabulate CellCoordinate; DG1 represents it exactly."""
    from dolfinx import fem

    space = fem.functionspace(mesh, ("DG", 1, (2,)))
    xi = fem.Function(space, name="reference_coordinates")
    xi.x.array.reshape(-1, 2)[space.dofmap.list] = space.element.interpolation_points
    return xi


def finite_tied_shear(mesh, displacement, rotation, normal):
    """Covariant MITC shear for a flat Q1 surface with finite director rotations."""
    from ._finite_shell import rotation_matrix

    xi = reference_coordinates(mesh)
    domain = mesh.ufl_domain()
    J = ufl.Jacobian(domain)
    tangent = J + ufl.grad(displacement)*J
    dr = ufl.grad(rotation)*J
    twist = ufl.grad(dr[:, 0])*J[:, 1]

    def component(i, j):
        slope = ufl.grad(tangent[:, i])*J[:, j]

        def edge(side):
            # Evaluate the bilinear rotation vector at the tying point
            # before exponentiation. Interpolating rotated normals is not
            # equivalent, and generally shortens the director.
            a, b = .5-xi[i], side-xi[j]
            theta = rotation + a*dr[:, i] + b*dr[:, j] + a*b*twist
            return ufl.dot(tangent[:, i]+b*slope, rotation_matrix(theta)*normal)

        return (1-xi[j])*edge(0.) + xi[j]*edge(1.)

    return ufl.JacobianInverse(domain).T*ufl.as_vector((component(0, 1), component(1, 0)))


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


def assumed_membrane(domain, u, xi, compatible):
    """Ko, Lee & Bathe (2017), Eqs. 20–26, in distortion-residual form."""
    J = ufl.Jacobian(domain)
    du = ufl.grad(u)*J
    r, s = 2*xi[0]-1, 2*xi[1]-1

    def coefficients(gradient):
        twist = .25*(ufl.grad(gradient[:, 0])*J[:, 1])
        return .5*gradient[:, 0]-s*twist, .5*gradient[:, 1]-r*twist, twist

    xr, xs, xd = coefficients(J)
    ur, us, ud = coefficients(du)
    area = ufl.cross(xr, xs)
    cr = ufl.dot(xd, ufl.cross(xs, area))/ufl.dot(area, area)
    cs = ufl.dot(xd, ufl.cross(area, xr))/ufl.dot(area, area)
    # Only the out-of-plane distortion contributes. Centre-plane convexity
    # implies |cr|+|cs| < 1. No fitted factor or additional solution unknown.
    delta = -ufl.dot(xd-cr*xr-cs*xs, ud-cr*ur-cs*us)/(1-cr**2-cs**2)
    correction = ufl.as_matrix(((s*s-1, r*s), (r*s, r*r-1)))
    inverse = 2*ufl.JacobianInverse(domain)
    return compatible + delta*(inverse.T*correction*inverse)


def warped_shear(domain, u, rotation, xi):
    """Tie each shear using the tangent and normal at that edge midpoint."""
    J = ufl.Jacobian(domain)
    du, dr = ufl.grad(u)*J, ufl.grad(rotation)*J
    twist = ufl.grad(J[:, 0])*J[:, 1]

    def component(i, j):
        shift = .5-xi[i]
        mid = rotation + shift*dr[:, i]
        slope = dr[:, j] + shift*(ufl.grad(dr[:, i])*J[:, j])
        mixed = ufl.grad(du[:, i])*J[:, j]
        transverse = J[:, j] + shift*twist

        def edge(offset):
            tangent = J[:, i]+offset*twist
            area = (1-2*i)*ufl.cross(tangent, transverse)
            difference = du[:, i]+offset*mixed-ufl.cross(mid+offset*slope, tangent)
            return ufl.dot(difference, area)/ufl.sqrt(ufl.dot(area, area))

        return (1-xi[j])*edge(-xi[j])+xi[j]*edge(1-xi[j])

    return ufl.JacobianInverse(domain).T*ufl.as_vector((component(0, 1), component(1, 0)))
