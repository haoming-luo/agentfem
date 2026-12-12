# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Experimental flat elastic plate contribution using P2/CR interpolation."""

import numpy as np
import ufl

from .core import OperatorForm


def reissner_mindlin_plate_operator(
    trial, test, *, bending_rigidity, shear_rigidity, poisson, name="K_plate"
) -> OperatorForm:
    """Return flat isotropic plate stiffness for scalar P2 and vector CR1.

    The mixed arguments contain transverse deflection then two section slopes
    (not Cartesian axial rotation components). Shear strain is grad(w)-theta.
    D=E*t**3/(12*(1-nu**2)); S=kappa*G*t, with consistent caller units.
    This fully integrated, nonconforming formulation is not a curved shell.
    """
    D, S, nu = map(float, (bending_rigidity, shear_rigidity, poisson))
    if not np.isfinite([D, S, nu]).all() or D <= 0 or S <= 0 or not -1 < nu < .5:
        raise ValueError("Plate requires positive finite D/S and -1 < poisson < 0.5.")
    domain = ufl.domain.extract_unique_domain(trial)
    if ufl.domain.extract_unique_domain(test) != domain:
        raise ValueError("Plate trial/test must share a mesh.")
    mesh = domain.ufl_cargo()
    if (mesh.topology.dim != 2 or mesh.geometry.dim != 2
            or domain.ufl_cell().cellname != "triangle"
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Plate requires affine triangles in a planar 2D domain.")
    for argument in (trial, test):
        children = argument.ufl_function_space().ufl_element().sub_elements
        if (len(children) != 2 or children[0].family_name != "P"
                or children[0].embedded_superdegree != 2 or children[0].discontinuous
                or children[0].reference_value_shape != ()
                or children[1].family_name != "CR" or children[1].embedded_superdegree != 1
                or children[1].reference_value_shape != (2,)):
            raise ValueError("Plate requires mixed scalar P2 / vector CR1 interpolation.")
    w, theta = ufl.split(trial)
    v, eta = ufl.split(test)
    curvature, virtual_curvature = ufl.sym(ufl.grad(theta)), ufl.sym(ufl.grad(eta))
    density = D * ((1-nu)*ufl.inner(curvature, virtual_curvature)
                   + nu*ufl.tr(curvature)*ufl.tr(virtual_curvature))
    density += S * ufl.inner(ufl.grad(w)-theta, ufl.grad(v)-eta)
    expression = density * ufl.Measure("dx", domain=domain,
                                       metadata={"quadrature_degree": 2})
    return OperatorForm(name=name, expression=expression, kind="reissner_mindlin_plate",
                        role="matrix", family="elastic_plate",
                        metadata={"bending_rigidity": D, "shear_rigidity": S,
                                  "poisson": nu, "kinematics": "small_rotation",
                                  "interpolation": "P2_CR1", "integration": "full",
                                  "scope": "flat_isotropic_plate"})


__all__ = ["reissner_mindlin_plate_operator"]
