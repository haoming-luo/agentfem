# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Small rotations of planar homogeneous plates."""
import numpy as np
import ufl

from .core import OperatorForm


def _components(field):
    if field.ufl_shape == (3,) and len(field.ufl_function_space().ufl_element().sub_elements) == 3:
        return field[0], ufl.as_vector((field[1], field[2]))
    return ufl.split(field)


def _interpolation(trial, test):
    domain = ufl.domain.extract_unique_domain(trial)
    if trial.ufl_function_space() != test.ufl_function_space():
        raise ValueError("Plate trial/test must share a space.")
    mesh = domain.ufl_cargo()
    if (mesh.topology.dim != 2 or mesh.geometry.dim != 2
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Plate requires a planar first-order geometry.")
    if domain.ufl_cell().cellname == "quadrilateral":
        from ..elements import quad8_plate_element
        if trial.ufl_function_space().ufl_element() != quad8_plate_element():
            raise ValueError("Use quad8_plate_element on quadrilaterals.")
        return "Q8"
    if domain.ufl_cell().cellname != "triangle":
        raise ValueError("Expected triangles or quadrilaterals.")
    for argument in (trial, test):
        children = argument.ufl_function_space().ufl_element().sub_elements
        if (len(children) != 2 or children[0].family_name != "P"
                or children[0].embedded_superdegree != 2 or children[0].discontinuous
                or children[0].reference_value_shape != ()
                or children[1].family_name != "CR" or children[1].embedded_superdegree != 1
                or children[1].reference_value_shape != (2,)):
            raise ValueError("Plate requires mixed scalar P2 / vector CR1 interpolation.")
    return "P2_CR1"


def reissner_mindlin_plate_operator(
    trial, test, *, bending_rigidity, shear_rigidity, poisson, name="K_plate",
    integration="full",
) -> OperatorForm:
    """Flat plate with transverse displacement and section slopes, not axial rotations.

    D=E*t**3/(12*(1-nu**2)), S=kappa*G*t. On Q8, selective integration
    retains 3x3 bending but uses 2x2 shear. P2/CR1 retains full integration.
    """
    D, S, nu = map(float, (bending_rigidity, shear_rigidity, poisson))
    if not np.isfinite([D, S, nu]).all() or D <= 0 or S <= 0 or not -1 < nu < .5:
        raise ValueError("Plate requires positive finite D/S and -1 < poisson < 0.5.")
    kind = _interpolation(trial, test)
    if integration != "full" and not (kind == "Q8" and integration == "selective"):
        raise ValueError("Use full integration or selective shear on Q8.")
    w, theta = _components(trial)
    v, eta = _components(test)
    curvature, virtual_curvature = ufl.sym(ufl.grad(theta)), ufl.sym(ufl.grad(eta))
    bending = D * ((1-nu)*ufl.inner(curvature, virtual_curvature)
                   + nu*ufl.tr(curvature)*ufl.tr(virtual_curvature))
    shear = S * ufl.inner(ufl.grad(w)-theta, ufl.grad(v)-eta)
    dx = ufl.dx(degree=4 if kind == "Q8" else 2)
    expression = (bending*dx + shear*ufl.dx(degree=2) if integration == "selective"
                  else (bending+shear)*dx)
    return OperatorForm(name=name, expression=expression, kind="reissner_mindlin_plate",
                        role="matrix", family="elastic_plate",
                        metadata={"bending_rigidity": D, "shear_rigidity": S,
                                  "poisson": nu, "kinematics": "small_rotation",
                                  "interpolation": kind, "integration": integration,
                                  "scope": "flat_isotropic_plate"})


def plate_mass_operator(trial, test, *, density, thickness, name="M_plate"):
    """Consistent translational and rotary inertia for the same section slopes."""
    kind = _interpolation(trial, test)
    rho, h = float(density), float(thickness)
    if not np.isfinite([rho, h]).all() or min(rho, h) <= 0:
        raise ValueError("Supply positive finite density and thickness.")
    w, theta = _components(trial)
    v, eta = _components(test)
    form = rho*(h*w*v + h**3/12*ufl.dot(theta, eta))*ufl.dx(degree=4)
    return OperatorForm(name=name, expression=form, kind="plate_mass", role="matrix",
                        family="elastic_plate", metadata={"density": rho, "thickness": h,
                                                         "interpolation": kind})


__all__ = ["reissner_mindlin_plate_operator", "plate_mass_operator"]
