# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded experimental faceted elastic shell operator."""

import numpy as np
import ufl

from .core import OperatorForm


def _dkt_curvature(domain, xi, u, director_change, normal):
    """Discrete Kirchhoff interpolation (Batoz, Bathe & Ho, 1980).

    Along an edge the normal slope is linear. The tangential slope
    follows a cubic Hermite trace of transverse displacement. Correct
    only its midpoint; 4*l_i*l_j is the quadratic midpoint basis.
    """
    J = ufl.Jacobian(domain)
    l = (1.-xi[0]-xi[1], xi[0], xi[1])
    corners = ((0., 0.), (1., 0.), (0., 1.))
    gradient = ufl.grad(director_change)
    for i,j in ((0,1), (1,2), (2,0)):
        a, b = ufl.as_vector(corners[i]), ufl.as_vector(corners[j])
        edge = J*(b-a)
        t = edge/ufl.sqrt(ufl.dot(edge, edge))
        midpoint = director_change + ufl.grad(director_change)*(J*((a+b)/2-xi))
        mismatch = ufl.dot(t, midpoint + ufl.grad(u).T*normal)
        gradient -= 6*mismatch*ufl.outer(t, ufl.grad(l[i]*l[j]))
    P = ufl.Identity(3)-ufl.outer(normal, normal)
    return ufl.sym(P*gradient*P)


def _is_dkt_pair(space):
    import basix.ufl
    p = basix.ufl.element("P", "triangle", 1, shape=(3,))
    return space.ufl_element() == basix.ufl.mixed_element([p, p])


def dkt_curvature(argument):
    """Small-rotation DKT curvature tensor in the ambient 3-D frame.

    Pass the trial, test or value of fields.shell(..., interpolation="DKT").
    Contract with section axes for material-point integration. The returned
    UFL expression uses tensor shear (twice it for engineering twist).
    """
    from ._mitc4 import reference_coordinates

    space = argument.ufl_function_space()
    domain = space.ufl_domain()
    if (not _is_dkt_pair(space)
            or space.mesh.geometry.dim != 3
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Use the affine triangular DKT shell field.")
    normal = ufl.CellNormal(domain)
    u, rotation = ufl.split(argument)
    return _dkt_curvature(domain, reference_coordinates(space.mesh), u,
                          ufl.cross(rotation, normal), normal)


def _strains(argument, domain, xi=None, *, warped=False, dkt=False):
    normal = ufl.CellNormal(domain)
    tangent = ufl.Identity(3) - ufl.outer(normal, normal)
    u, rotation = ufl.split(argument)
    director_change = ufl.cross(rotation, normal)
    membrane = ufl.sym(tangent * ufl.grad(u) * tangent)
    curvature = ufl.sym(tangent * ufl.grad(director_change) * tangent)
    if domain.ufl_cell().cellname == "quadrilateral":
        from ._mitc4 import reference_coordinates, tied_shear
        if xi is None:
            xi = reference_coordinates(argument.ufl_function_space().mesh)
        if warped:
            from ._mitc4 import assumed_membrane, warped_shear
            membrane = assumed_membrane(domain, u, xi, membrane)
            # Differentiate grad(u + z*director_change) on X + z*n at z=0.
            # The change of basis cancels director rotation in rigid motion.
            curvature -= ufl.sym(tangent*ufl.grad(u)*ufl.grad(normal)*tangent)
            shear = warped_shear(domain, u, rotation, xi)
        else:
            shear = tied_shear(domain, u, rotation, normal, xi)
    elif dkt:
        if xi is None:
            from ._mitc4 import reference_coordinates
            xi = reference_coordinates(argument.ufl_function_space().mesh)
        curvature = _dkt_curvature(domain, xi, u, director_change, normal)
        shear = ufl.zero(3)
    else:
        shear = tangent * (ufl.grad(u).T * normal + director_change)
    drilling = ufl.dot(rotation - .5*ufl.curl(u), normal)
    return membrane, curvature, shear, drilling


def linear_shell_operator(trial, test, *, young, poisson, thickness,
                          shear_correction=5/6, drilling_scale=None, name="K_shell"):
    """Small-rotation, isotropic shell on a 3D midsurface.

    Use fields.shell(domain) for global translation and axial rotation.
    Affine triangles use P2/CR1 or optional CST+DKT (no transverse shear).
    Four-node facets use MITC4 shear with
    MITC4+ membrane tying on warped meshes. The section is homogeneous
    and symmetric about its reference midsurface.
    The drilling term is numerical, not an extra material modulus.
    DKT uses a weak regularization of the unused facet-normal rotation.
    """
    if drilling_scale is None:
        children = trial.ufl_function_space().ufl_element().sub_elements
        dkt = (ufl.domain.extract_unique_domain(trial).ufl_cell().cellname == "triangle"
               and len(children) == 2 and children[0].embedded_superdegree == 1)
        drilling_scale = 1.e-6 if dkt else 1.
    if ufl.domain.extract_unique_domain(trial).ufl_cell().cellname == "quadrilateral":
        return _mitc4_plus_operator(trial, test, young=young, poisson=poisson,
                                    thickness=thickness, shear_correction=shear_correction,
                                    drilling_scale=drilling_scale, name=name)
    return _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                         drilling_scale, name, quadrilateral=False)


def _mitc4_operator(trial, test, *, young, poisson, thickness,
                    shear_correction=5/6, drilling_scale=1., name="K_shell"):
    """Internal elastic four-node candidate. Not admitted for nonlinear shells."""
    return _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                         drilling_scale, name, quadrilateral=True)


def _mitc4_plus_operator(trial, test, *, young, poisson, thickness,
                         shear_correction=5/6, drilling_scale=1., name="K_shell"):
    """Internal normal-director candidate with 2017 MITC4+ membrane tying."""
    return _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                         drilling_scale, name, quadrilateral=True, allow_warp=True)


def _section_parameters(young, poisson, thickness, shear_correction, drilling_scale):
    E, nu, t, k, drill = map(float, (young, poisson, thickness,
                                    shear_correction, drilling_scale))
    if (not np.isfinite([E, nu, t, k, drill]).all()
            or min(E, t, k, drill) <= 0 or not -1 < nu < .5):
        raise ValueError("Shell needs positive finite E/t/k/drilling and -1 < nu < 0.5.")
    return E, nu, t, k, drill


def _check_nonlinear_shell(space, *, young, poisson, thickness,
                           shear_correction=5/6, drilling_scale=1.):
    """Nonlinear shell kinematics assume affine triangular facets."""
    _section_parameters(young, poisson, thickness, shear_correction, drilling_scale)
    _check_triangle(space.mesh.ufl_domain(), space.mesh, space)


def _elastic_form(trial, test, young, poisson, thickness, shear_correction,
                  drilling_scale, name, *, quadrilateral, allow_warp=False):
    E, nu, t, k, drill = _section_parameters(young, poisson, thickness, shear_correction,
                                             drilling_scale)
    domain = ufl.domain.extract_unique_domain(trial)
    if ufl.domain.extract_unique_domain(test) != domain:
        raise ValueError("Shell trial/test must share a mesh.")
    mesh = domain.ufl_cargo()
    xi = None
    warped = False
    if quadrilateral:
        from ._mitc4 import check_space, reference_coordinates
        warped = check_space(domain, trial, test, allow_warp=allow_warp)
        xi = reference_coordinates(trial.ufl_function_space().mesh)
    dkt = False
    if not quadrilateral:
        dkt = all(_is_dkt_pair(a.ufl_function_space()) for a in (trial, test))
        if dkt:
            if mesh.geometry.dim != 3 or domain.ufl_coordinate_element().embedded_superdegree != 1:
                raise ValueError("DKT requires affine triangular facets embedded in 3D.")
            if shear_correction != 5/6:
                raise ValueError("DKT has no shear correction.")
            from ._mitc4 import reference_coordinates
            xi = reference_coordinates(trial.ufl_function_space().mesh)
        else:
            _check_triangle(domain, mesh, trial.ufl_function_space(), test.ufl_function_space())
    e, b, g, d = _strains(trial, domain, xi, warped=warped, dkt=dkt)
    ev, bv, gv, dv = _strains(test, domain, xi, warped=warped, dkt=dkt)

    from ..backends._coefficients import live_scalars
    parameters = E, nu, t, k, drill
    E, nu, t, k, drill = live_scalars(trial, *parameters)

    def isotropic(a, v):
        return (1-nu)*ufl.inner(a, v) + nu*ufl.tr(a)*ufl.tr(v)

    density = E*t/(1-nu**2)*isotropic(e, ev)
    density += E*t**3/(12*(1-nu**2))*isotropic(b, bv)
    density += k*E*t/(2*(1+nu))*ufl.inner(g, gv)
    density += drill*E*t**3/ufl.CellDiameter(domain)**2*d*dv
    E, nu, t, k, drill = parameters
    return OperatorForm(name=name, expression=density*ufl.Measure(
        "dx", domain=domain, metadata={"quadrature_degree": 2}),
        kind="linear_shell", role="matrix", family="elastic_shell",
        metadata={"young": E, "poisson": nu, "thickness": t,
                  "shear_correction": k, "drilling_scale": drill,
                  "kinematics": "small_rotation",
                  "interpolation": ("DKT" if dkt else "MITC4_PLUS_Q1_Q1" if warped else
                                    "MITC4_Q1_Q1" if quadrilateral else "P2_CR1"),
                  "scope": ("experimental_bilinear_normal_director" if warped else
                            "experimental_faceted_isotropic_midsurface")})


def _check_triangle(domain, mesh, *spaces):
    if (mesh.topology.dim != 2 or mesh.geometry.dim != 3
            or domain.ufl_cell().cellname != "triangle"
            or domain.ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Shell needs affine triangular surface cells embedded in 3D.")
    for space in spaces:
        children = space.ufl_element().sub_elements
        if (len(children) != 2 or children[0].family_name != "P"
                or children[0].discontinuous or children[0].embedded_superdegree != 2
                or children[1].family_name != "CR" or children[1].embedded_superdegree != 1
                or any(child.reference_value_shape != (3,) for child in children)):
            raise ValueError("Shell needs mixed vector P2 / vector CR1 interpolation.")
