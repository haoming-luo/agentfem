# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Small-rotation straight beams on affine 3D line meshes."""

from __future__ import annotations

import numpy as np
import ufl

from .core import OperatorForm


def axial_member_operator(trial, test, *, axial_rigidity, offset=None, name="K_axial"):
    """Linear truss on affine 3D intervals. Each segment defines its own tangent.

    With a constant global offset from reference line to member, use six
    components (U, rotation) and a rigid arm. Otherwise use three translations.
    This contributes axial stiffness only; constrain mechanisms separately.
    """
    from ..backends._coefficients import live_scalars

    domain = ufl.domain.extract_unique_domain(trial)
    element = trial.ufl_function_space().ufl_element()
    size = 3 if offset is None else 6
    if (domain.ufl_cargo().topology.dim != 1 or domain.ufl_cargo().geometry.dim != 3
            or domain.ufl_coordinate_element().embedded_superdegree != 1
            or trial.ufl_function_space() != test.ufl_function_space()
            or trial.ufl_shape != (size,) or element.discontinuous
            or element.family_name != "P" or element.embedded_superdegree != 1):
        raise ValueError(f"Require {size} continuous P1 components on a 3D line.")
    ea = float(axial_rigidity)
    if not np.isfinite(ea) or ea <= 0:
        raise ValueError("Axial rigidity must be positive and finite.")
    data = {"axial_rigidity": ea}
    if offset is not None:
        from dolfinx import fem
        arm = np.asarray(offset, dtype=float)
        if arm.shape != (3,) or not np.isfinite(arm).all():
            raise ValueError("Provide a finite global offset vector.")
        data["offset"] = arm.tolist()
        r = fem.Constant(trial.ufl_function_space().mesh, arm)
    J = ufl.Jacobian(domain)[:, 0]
    tangent = J / ufl.sqrt(ufl.dot(J, J))

    def strain(v):
        center = ufl.as_vector([v[i] for i in range(3)])
        if offset is not None:
            rotation = ufl.as_vector([v[i] for i in range(3, 6)])
            center = center + ufl.cross(rotation, r)
        return ufl.dot(tangent, ufl.grad(center)*tangent)

    EA, = live_scalars(trial, ea)
    return OperatorForm(name=name, kind="axial_member", family="elastic_beam", role="matrix",
                        expression=EA*strain(trial)*strain(test)*ufl.dx, metadata=data)


def timoshenko_beam_operator(
    trial,
    test,
    *,
    frame,
    rigidities,
    name="K_beam",
) -> OperatorForm:
    """Build a straight P1/P1 beam's six-channel elastic stiffness.

    ``trial`` and ``test`` are six-component UFL arguments, ordered as global
    translation then infinitesimal rotation. Rows of ``frame`` are tangent,
    first section axis and second section axis. ``rigidities`` are positive
    ``(EA, GA1, GA2, GJ, EI1, EI2)``; shear areas include correction factors.
    Shear alone uses one-point integration. Other terms use exact integration.
    Constant principal-section properties and affine straight cells are required.
    """
    basis, domain = _beam_basis(trial, test, frame)
    stiffness = np.asarray(rigidities, dtype=float)
    if (stiffness.shape != (6,) or not np.isfinite(stiffness).all()
            or np.any(stiffness <= 0)):
        raise ValueError("Beam rigidities (EA, GA1, GA2, GJ, EI1, EI2) must be positive.")
    tangent, axis1, axis2 = tuple(ufl.as_vector(row) for row in basis)

    def measures(field):
        translation = ufl.as_vector([field[i] for i in range(3)])
        rotation = ufl.as_vector([field[i] for i in range(3, 6)])
        du = ufl.dot(ufl.grad(translation), tangent)
        dr = ufl.dot(ufl.grad(rotation), tangent)
        shear = du - ufl.cross(rotation, tangent)
        return (ufl.dot(du, tangent), ufl.dot(shear, axis1),
                ufl.dot(shear, axis2), ufl.dot(dr, tangent),
                ufl.dot(dr, axis1), ufl.dot(dr, axis2))

    strain, virtual = measures(trial), measures(test)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
    dx_shear = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 0})
    expression = sum(stiffness[i] * strain[i] * virtual[i] *
                     (dx_shear if i in (1, 2) else dx) for i in range(6))
    return OperatorForm(
        name=name, expression=expression, kind="timoshenko_beam", role="matrix",
        family="elastic_beam",
        metadata={"kinematics": "infinitesimal_rotation", "frame": basis.tolist(),
                  "rigidities": stiffness.tolist(),
                  "rigidity_order": ["EA", "GA1", "GA2", "GJ", "EI1", "EI2"],
                  "shear_integration": "one_point", "scope": "straight_P1_P1"},
    )


def _beam_basis(trial, test, frame):
    basis = np.asarray(frame, dtype=float)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), rtol=0, atol=1e-12)
            or np.linalg.det(basis) < 0):
        raise ValueError("Beam frame must be a right-handed orthonormal 3x3 matrix.")
    domain = ufl.domain.extract_unique_domain(trial)
    if ufl.domain.extract_unique_domain(test) != domain or trial.ufl_shape != (6,) or test.ufl_shape != (6,):
        raise ValueError("Beam trial/test require six components on the same mesh.")
    mesh = domain.ufl_cargo()
    if mesh.topology.dim != 1 or mesh.geometry.dim != 3:
        raise ValueError("Beam operator requires a line mesh embedded in 3D.")
    for argument in (trial, test):
        element = argument.ufl_function_space().ufl_element()
        if (element.embedded_superdegree != 1 or element.discontinuous
                or element.family_name != "P"):
            raise ValueError("Straight beams require the admitted P1/P1 interpolation.")
    if domain.ufl_coordinate_element().embedded_superdegree != 1:
        raise ValueError("Beam operator requires affine geometry.")
    # Check every owned cell before admitting the fixed material frame. The
    # orientation of connectivity is immaterial; physical tangent is declared.
    n = mesh.topology.index_map(1).size_local
    geometry = mesh.geometry.x[mesh.geometry.dofmaps[0][:n]]
    chords = geometry[:, 1] - geometry[:, 0]
    lengths = np.linalg.norm(chords, axis=1)
    valid = np.all(lengths > 0) and np.all(
        np.linalg.norm(np.cross(chords, basis[0]), axis=1) <= 1e-12 * lengths)
    if not all(mesh.comm.allgather(bool(valid))):
        raise ValueError("All beam cells must be parallel to the declared tangent.")

    return basis, domain


def timoshenko_mass_operator(trial, test, *, frame, line_density, rotary_inertias, name="M_beam"):
    """Consistent mass for the six-DOF Timoshenko beam.

    Supply mass per length and three principal *mass* moments per length
    about the tangent and both section axes. For a homogeneous section these
    are rho*(I1+I2, I1, I2); Saint-Venant J is not a polar moment.
    """
    basis, domain = _beam_basis(trial, test, frame)
    rho = float(line_density)
    inertias = np.asarray(rotary_inertias, dtype=float)
    if (not np.isfinite(rho) or rho <= 0 or inertias.shape != (3,)
            or not np.isfinite(inertias).all() or np.any(inertias <= 0)):
        raise ValueError("Positive line density and three positive rotary mass inertias required.")
    u, v = (ufl.as_vector([arg[i] for i in range(3, 6)]) for arg in (trial, test))
    linear = rho * sum(trial[i]*test[i] for i in range(3))
    rotary = ufl.dot(u, ufl.dot(ufl.as_matrix(basis.T @ np.diag(inertias) @ basis), v))
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 2})
    return OperatorForm(name=name, expression=(linear + rotary)*dx, kind="timoshenko_mass",
                        role="matrix", family="elastic_beam",
                        metadata={"frame": basis.tolist(), "line_density": rho,
                                  "rotary_inertias": inertias.tolist(), "mass": "consistent"})


def euler_bernoulli_beam_operator(trial, test, *, frame, rigidities, name="K_beam"):
    """Cubic Hermite bending with linear axial displacement and twist.

    The nodal layout is the same as for the straight Timoshenko beam. Supply
    (EA, GJ, EI1, EI2) about the declared principal axes. Hermite interpolation
    is internal to the element; load terms must be work-equivalent nodal forces
    and moments. The P1 storage field represents *nodal* data only.
    """
    basis, domain = _beam_basis(trial, test, frame)
    values = np.asarray(rigidities, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Positive finite rigidities (EA, GJ, EI1, EI2) required.")
    a, b = (_hermite_modes(arg, basis) for arg in (trial, test))
    # Exact integrated curvature products: orthogonal Legendre coefficients.
    form = values[0]*a[0]*b[0] + values[1]*a[1]*b[1]
    h = ufl.CellDiameter(domain)
    for i, rigidity in enumerate(values[2:]):
        du, dv = a[2][i], b[2][i]
        form += rigidity*(du[1]*dv[1] + (12./h**2)*du[2]*dv[2])
    midpoint = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 0})
    return OperatorForm(name=name, expression=form*midpoint, kind="euler_bernoulli_beam",
                        role="matrix", family="elastic_beam",
                        metadata={"frame": basis.tolist(), "rigidities": values.tolist(),
                                  "interpolation": "cubic_hermite", "scope": "straight"})


def _hermite_modes(arg, basis, *, axes=None, scale=1.):
    """Cell midpoint data: axial/twist gradients and two transverse channels.

    For s in [-1,1], each transverse slope is d + h*r'/2 P1(s) + (r-d) P2(s),
    with d the chord slope and r the mean of the nodal slopes. Pj are Legendre
    polynomials. The midpoint measure only extracts nodal averages; the
    physical energy integrals use the full polynomial, not reduced quadrature.
    """
    reference = ufl.as_vector(basis[0])
    tangent, e1, e2 = axes if axes is not None else map(ufl.as_vector, basis)
    u, omega = (ufl.as_vector([arg[i+j] for j in range(3)]) for i in (0, 3))
    derivative = ufl.dot(ufl.grad(u), reference)/scale
    kappa = ufl.dot(ufl.grad(omega), reference)/scale
    # Bending about axis e produces displacement along e cross tangent.
    modes = []
    for axis in (e1, e2):
        d = ufl.dot(derivative, ufl.cross(axis, tangent))
        modes.append((d, ufl.dot(kappa, axis), ufl.dot(omega, axis)-d))
    return ufl.dot(derivative, tangent), ufl.dot(kappa, tangent), modes


def euler_bernoulli_mass_operator(trial, test, *, frame, line_density, polar_inertia,
                                  bending_inertias=(0., 0.), name="M_beam",
                                  planar_configuration=None):
    """Consistent mass, with optional rotary inertia per length about e1, e2.

    planar_configuration holds a frozen previous displacement on the same
    beam. In that case use current length and a chord frame rotating about
    e2; the supplied densities are per *current* length.
    """
    inertias = np.asarray(bending_inertias, dtype=float)
    if inertias.shape != (2,) or not np.isfinite(inertias).all() or np.any(inertias < 0):
        raise ValueError("Specify two non-negative finite bending mass moments per length.")
    basis, domain = _beam_basis(trial, test, frame)
    rho, polar = float(line_density), float(polar_inertia)
    if not np.isfinite([rho, polar]).all() or min(rho, polar) <= 0:
        raise ValueError("Positive finite line density and polar mass moment required.")
    tangent, e1, e2 = (ufl.as_vector(row) for row in basis)
    h = ufl.CellDiameter(domain)

    scale = 1.
    axes = (tangent, e1, e2)
    if planar_configuration is not None:
        from ..fields import unwrap
        prior = unwrap(planar_configuration)
        if prior.ufl_function_space() != trial.ufl_function_space():
            raise ValueError("Planar configuration must share the beam space.")
        xyz = ufl.as_vector([prior[i] for i in range(3)])
        du = ufl.dot(ufl.grad(xyz), tangent)
        chord = tangent*(1.+ufl.dot(du, tangent)) + e1*ufl.dot(du, e1)
        scale = ufl.sqrt(ufl.dot(chord, chord))
        h = h*scale
        tangent = chord/scale
        e1 = ufl.cross(e2, tangent)
        axes = (tangent, e1, e2)

    def coefficients(field):
        # Exact Legendre expansion of the cubic interpolant, using the
        # midpoint to extract nodal averages (not a lumped mass quadrature).
        u, omega = (ufl.as_vector([field[i+j] for j in range(3)]) for i in (0, 3))
        du, twist, modes = _hermite_modes(field, basis, axes=axes, scale=scale)
        yield rho, ufl.dot(u, tangent)
        yield rho/3, h*du/2
        yield polar, ufl.dot(omega, tangent)
        yield polar/3, h*twist/2
        for rotary, axis, (d, dr, diff) in zip(inertias, (e1, e2), modes):
            mid = ufl.dot(u, ufl.cross(axis, tangent))
            yield rho, mid - h**2*dr/12
            yield rho/3, h*(d/2 - diff/10)
            yield rho/5, h**2*dr/12
            yield rho/7, h*diff/10
            if rotary:
                yield rotary, d
                yield rotary/3, h*dr/2
                yield rotary/5, diff

    mass = sum(weight*u*v for (weight,u), (_,v) in zip(coefficients(trial), coefficients(test)))
    midpoint = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 0})
    return OperatorForm(name=name, expression=(mass*scale)*midpoint, kind="euler_bernoulli_mass",
                        role="matrix", family="elastic_beam",
                        metadata={"frame": basis.tolist(), "line_density": rho,
                                  "bending_inertias": inertias.tolist(), "polar_inertia": polar, "mass": "consistent",
                                  "configuration": "reference" if planar_configuration is None else "planar_chord"})


def beam_geometric_stiffness(trial, test, *, frame, axial_force, theory, name="KG_beam"):
    """Conservative transverse initial-stress stiffness; compression is negative."""
    basis, domain = _beam_basis(trial, test, frame)
    force = float(axial_force)
    if not np.isfinite(force) or force == 0. or theory not in ("timoshenko", "euler_bernoulli"):
        raise ValueError("Specify nonzero signed axial force and timoshenko or euler_bernoulli.")
    a, b = (_hermite_modes(arg, basis)[2] for arg in (trial, test))
    h = ufl.CellDiameter(domain)
    work = sum(u[0]*v[0] for u, v in zip(a,b))
    if theory == "euler_bernoulli":
        work += sum(h**2/12*u[1]*v[1] + u[2]*v[2]/5 for u,v in zip(a,b))
    midpoint = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 0})
    return OperatorForm(name=name, expression=force*work*midpoint, kind="beam_geometric",
                        role="matrix", family="elastic_beam",
                        metadata={"frame": basis.tolist(), "axial_force": force, "theory": theory})


__all__ = ["timoshenko_beam_operator", "timoshenko_mass_operator",
           "euler_bernoulli_beam_operator", "euler_bernoulli_mass_operator",
           "beam_geometric_stiffness", "axial_member_operator"]
