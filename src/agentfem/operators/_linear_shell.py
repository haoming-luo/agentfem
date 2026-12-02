# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Private faceted elastic shell candidate; benchmark admission is separate."""

import numpy as np
import ufl

from .core import OperatorForm


def linear_shell_operator(trial, test, *, young, poisson, thickness,
                          shear_correction=5/6, drilling_scale=1., name="K_shell"):
    """Small-rotation P2/CR shell on affine triangles embedded in 3D.

    Unknowns are global translation and axial rotation vectors. The section
    is homogeneous, isotropic and symmetric about its reference midsurface.
    The drilling term is numerical, not an extra material modulus.
    """
    E, nu, t, k, drill = map(float, (young, poisson, thickness,
                                    shear_correction, drilling_scale))
    if (not np.isfinite([E, nu, t, k, drill]).all()
            or min(E, t, k, drill) <= 0 or not -1 < nu < .5):
        raise ValueError("Shell needs positive finite E/t/k/drilling and -1 < nu < 0.5.")
    domain = ufl.domain.extract_unique_domain(trial)
    if ufl.domain.extract_unique_domain(test) != domain:
        raise ValueError("Shell trial/test must share a mesh.")
    mesh = domain.ufl_cargo()
    if (mesh.topology.dim != 2 or mesh.geometry.dim != 3
            or domain.ufl_cell().cellname != "triangle"
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Shell needs affine triangular surface cells embedded in 3D.")
    for argument in (trial, test):
        children = argument.ufl_function_space().ufl_element().sub_elements
        if (len(children) != 2 or children[0].family_name != "P"
                or children[0].discontinuous or children[0].embedded_superdegree != 2
                or children[1].family_name != "CR" or children[1].embedded_superdegree != 1
                or any(child.reference_value_shape != (3,) for child in children)):
            raise ValueError("Shell needs mixed vector P2 / vector CR1 interpolation.")
    normal = ufl.CellNormal(domain)
    tangent = ufl.Identity(3) - ufl.outer(normal, normal)

    def strains(argument):
        u, rotation = ufl.split(argument)
        director_change = ufl.cross(rotation, normal)
        membrane = ufl.sym(tangent * ufl.grad(u) * tangent)
        curvature = ufl.sym(tangent * ufl.grad(director_change) * tangent)
        shear = tangent * (ufl.grad(u).T * normal + director_change)
        drilling = ufl.dot(rotation - .5*ufl.curl(u), normal)
        return membrane, curvature, shear, drilling

    e, b, g, d = strains(trial)
    ev, bv, gv, dv = strains(test)

    def isotropic(a, v):
        return (1-nu)*ufl.inner(a, v) + nu*ufl.tr(a)*ufl.tr(v)

    density = E*t/(1-nu**2)*isotropic(e, ev)
    density += E*t**3/(12*(1-nu**2))*isotropic(b, bv)
    density += k*E*t/(2*(1+nu))*ufl.inner(g, gv)
    density += drill*E*t**3/ufl.CellDiameter(domain)**2*d*dv
    return OperatorForm(name=name, expression=density*ufl.Measure(
        "dx", domain=domain, metadata={"quadrature_degree": 2}),
        kind="linear_shell", role="matrix", family="elastic_shell",
        metadata={"young": E, "poisson": nu, "thickness": t,
                  "shear_correction": k, "drilling_scale": drill,
                  "kinematics": "small_rotation", "interpolation": "P2_CR1",
                  "scope": "experimental_faceted_isotropic_midsurface"})
