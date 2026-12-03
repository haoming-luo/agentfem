# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private finite-rotation elastic shell energy for mechanism verification.

This is a total-rotation candidate, not an admitted forming Step. Constitutive
plasticity and accepted director history require their own global integration.
"""

import ufl

from ._linear_shell import linear_shell_operator


def rotation_matrix(vector):
    """Exponential map with analytic zero-angle limits through second order."""
    x, y, z = vector[0], vector[1], vector[2]
    skew = ufl.as_matrix(((0., -z, y), (z, 0., -x), (-y, x, 0.)))
    q = ufl.dot(vector, vector)
    angle = ufl.sqrt(ufl.max_value(q, 1e-16))
    a = ufl.conditional(ufl.lt(q, 1e-8), 1-q/6+q*q/120-q*q*q/5040,
                        ufl.sin(angle)/angle)
    b = ufl.conditional(ufl.lt(q, 1e-8), .5-q/24+q*q/720-q*q*q/40320,
                        (1-ufl.cos(angle))/(angle*angle))
    return ufl.Identity(3) + a*skew + b*skew*skew


def elastic_shell_energy(state, *, young, poisson, thickness,
                         shear_correction=5/6, drilling_scale=1.):
    """Objective surface energy on an initially faceted midsurface.

    Membrane Green strain and director curvature are work conjugate to local
    reference resultants. The elastic section assumes small material strains;
    rotations need not be small. Reference normals are cellwise constant.
    """
    space = state.function_space
    # Reuse the admitted geometry/interpolation/material checks.
    linear_shell_operator(ufl.TrialFunction(space), ufl.TestFunction(space),
        young=young, poisson=poisson, thickness=thickness,
        shear_correction=shear_correction, drilling_scale=drilling_scale)
    domain = space.mesh
    normal = ufl.CellNormal(domain)
    P = ufl.Identity(3)-ufl.outer(normal, normal)
    displacement, theta = ufl.split(state)
    R = rotation_matrix(theta)
    director = R*normal
    F = ufl.Identity(3)+ufl.grad(displacement)
    strain = .5*(P*F.T*F*P-P)
    curvature = ufl.sym(P*F.T*ufl.grad(director)*P)
    shear = P*F.T*director
    relative = R.T*F
    axial = .5*ufl.as_vector((relative[2, 1]-relative[1, 2],
                              relative[0, 2]-relative[2, 0],
                              relative[1, 0]-relative[0, 1]))
    drill = ufl.dot(axial, normal)

    def quadratic(a):
        return (1-poisson)*ufl.inner(a, a)+poisson*ufl.tr(a)**2

    energy = young*thickness/(2*(1-poisson**2))*quadratic(strain)
    energy += young*thickness**3/(24*(1-poisson**2))*quadratic(curvature)
    energy += shear_correction*young*thickness/(4*(1+poisson))*ufl.inner(shear, shear)
    energy += .5*drilling_scale*young*thickness**3/ufl.CellDiameter(domain)**2*drill**2
    return energy*ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})


__all__ = ()
