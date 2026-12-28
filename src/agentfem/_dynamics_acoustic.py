# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Pressure harmonics coupled to thin, massless cylindrical shell segments."""

from dataclasses import dataclass

import numpy as np


def fourier_pressure_operators(pressure, *, density, sound_speed, harmonic):
    """Return (gradient, compressibility) for p(r,z) cos(n theta) in an annulus."""
    import ufl
    from . import operators
    from .dynamics import _positive_integer

    n = _positive_integer(harmonic, name="harmonic")
    V = pressure.space
    if (
        pressure.value.ufl_shape
        or V.mesh.geometry.dim != 2
        or V.mesh.topology.dim != 2
        or V.mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
        or not np.isfinite([density, sound_speed]).all()
        or min(density, sound_speed) <= 0
        or V.mesh.comm.size != 1
        or np.min(V.mesh.geometry.x[:, 0]) <= 0
    ):
        raise ValueError("Require serial annular scalar pressure, positive density and sound speed.")
    r = ufl.SpatialCoordinate(V.mesh)[0]
    p, v = pressure.trial, pressure.test
    degree = 2 * V.ufl_element().embedded_superdegree
    gradient = np.pi * (r * ufl.dot(ufl.grad(p), ufl.grad(v)) + n * n * p * v / r) / density
    capacity = np.pi * r * p * v / (density * sound_speed**2)
    return (
        operators.from_ufl(gradient * ufl.dx(degree=degree), name="pressure_gradient"),
        operators.from_ufl(capacity * ufl.dx(degree=degree + 2), name="compressibility"),
    )


def condense_massless_structure(stiffness, coupling, fluid_mass):
    """Return effective mass and displacement map for K u = B.T p.

    Assumes conservative, uniquely supported structure, no structural inertia.
    """
    K, B, M = (np.asarray(a) for a in (stiffness, coupling, fluid_mass))
    if (
        any(a.ndim != 2 or not np.isrealobj(a) or not np.isfinite(a).all() for a in (K, B, M))
        or min(B.shape) < 1
        or K.shape != (B.shape[1],) * 2
        or M.shape != (B.shape[0],) * 2
        or any(np.linalg.norm(a - a.T) > 1.0e-12 * np.linalg.norm(a) for a in (K, M))
    ):
        raise ValueError("Use symmetric K, M and compatible real pressure-by-structure coupling.")
    if np.linalg.eigvalsh(M)[0] < -1.e-12 * np.linalg.norm(M):
        raise ValueError("Require positive semidefinite fluid mass before condensation.")
    try:
        np.linalg.cholesky(K)
        displacements = np.linalg.solve(K, B.T)
        effective = M + B @ displacements
        np.linalg.cholesky(effective)
    except np.linalg.LinAlgError as error:
        raise ValueError("Require positive definite supported stiffness and effective mass.") from error
    return effective, displacements


@dataclass(frozen=True)
class CylindricalShell:
    """Isotropic wall midsurface radius and Kirchhoff section; no inertia."""

    radius: float
    thickness: float
    young: float
    poisson: float

    def __post_init__(self):
        if (
            not np.isfinite([self.radius, self.thickness, self.young, self.poisson]).all()
            or min(self.thickness, self.young) <= 0
            or self.radius <= self.thickness / 2
            or not -1 < self.poisson < 0.5
        ):
            raise ValueError("Invalid shell section. Require R > t/2, E,t > 0 and -1 < nu < 0.5.")

    def _segment(self, h, n):
        """Nodal (radial, tangential, -radial slope); zero axial displacement."""
        from .operators.line_shell import _hermite, _section

        R, E, nu, t = self.radius, self.young, self.poisson, self.thickness
        shear = E * t / (2 * (1 + nu))
        k = np.zeros((6, 6))
        trace = np.zeros((2, 6))
        # Cubic radial displacement: hoop energy has degree six.
        u0, v0, theta0, u1, v1, theta1 = np.eye(6)
        chord = (u1 - u0) / h
        dv = (v1 - v0) / h
        for xi, w in zip(*np.polynomial.legendre.leggauss(4)):
            s = (xi + 1) / 2
            delta, du, kz = _hermite(s, h, chord, theta0 + chord, theta1 + chord)
            u = (1 - s) * u0 + s * u1 + delta
            v = (1 - s) * v0 + s * v1
            hoop = (u + n * v) / R
            kt = -n * (n * u + v) / R**2
            twist = -2 * (n * du + dv) / R
            _, hoop_force = _section((0.0, hoop), E, nu, t, True)
            mz, mt = _section((kz, kt), E, nu, t**3 / 12, True)
            membrane = np.outer(hoop, hoop_force) + shear * np.outer(dv, dv)
            bending = np.outer(kz, mz) + np.outer(kt, mt) + shear * t**2 / 12 * np.outer(twist, twist)
            k += np.pi * R * h * w / 2 * (membrane + bending)
            trace += np.pi * h * w / 2 * np.outer([1 - s, s], u)
        return k, trace


@dataclass(frozen=True)
class WetModes:
    """Pressure eigenbasis, shell response per pressure mode and fluid residual."""

    pressure: object
    displacement: np.ndarray
    residuals: np.ndarray


def cylindrical_shell_modes(
    pressure,
    *,
    inner,
    outer,
    density,
    sound_speed,
    harmonic,
    ground_stiffness,
    link_stiffness=0.0,
    modes=1,
    max_free_dofs=1024,
):
    """Coupled annular modes. Axial motion and both end slopes are fixed.

    A shell node follows each P1/Q1 fluid edge node. Both in-plane components at
    the bottom of each wall carry the stated ground and connecting springs.
    """
    from . import problems
    from ._modal_search import _dense_step
    from .dynamics import _positive_integer, solve_dense_modes, ModalBasis

    count = _positive_integer(modes, name="modes")
    if not all(isinstance(wall, CylindricalShell) for wall in (inner, outer)):
        raise TypeError("Specify inner and outer CylindricalShell sections.")
    ground = np.asarray(ground_stiffness, dtype=float)
    if (
        ground.shape != (2,)
        or not np.isfinite([*ground, link_stiffness]).all()
        or min(*ground, link_stiffness) < 0
    ):
        raise ValueError("Use two nonnegative base stiffnesses and a nonnegative link.")
    if harmonic == 1 and (ground.prod() + ground.sum() * link_stiffness <= 0):
        raise ValueError("Both rigid translations need support at harmonic one.")
    el = pressure.space.ufl_element()
    if el.family_name != "P" or el.discontinuous or el.embedded_superdegree != 1:
        raise ValueError("Shell coupling requires a continuous P1 or Q1 pressure field.")
    gradient, capacity = fourier_pressure_operators(
        pressure, density=density, sound_speed=sound_speed, harmonic=harmonic
    )
    step = problems.modal_analysis(target=pressure, stiffness=gradient, mass=capacity, modes=count)
    V, free, A, C = _dense_step(step, max_free_dofs)
    if count > len(free):
        raise ValueError("Too many requested modes for the pressure field.")
    r, z = V.tabulate_dof_coordinates()[free, :2].T
    K = np.array(
        [[ground[0] + link_stiffness, -link_stiffness], [-link_stiffness, ground[1] + link_stiffness]]
    )
    from dolfinx import mesh as dmesh

    walls, total = [], 0
    for wall, sign, radius in ((inner, -1, r.min()), (outer, 1, r.max())):
        if not np.isclose(wall.radius - sign * wall.thickness / 2, radius, rtol=1.0e-9, atol=0):
            raise ValueError("Fluid boundary must coincide with the wetted face of each shell.")
        ids = np.flatnonzero(np.isclose(r, radius, rtol=1.0e-10, atol=0))
        ids = ids[np.argsort(z[ids])]
        facets = dmesh.locate_entities_boundary(
            V.mesh, 1, lambda X, R=radius: np.isclose(X[0], R, rtol=1.0e-10, atol=0)
        )
        if (
            len(ids) < 2
            or len(facets) != len(ids) - 1
            or not np.allclose(z[ids[[0, -1]]], [z.min(), z.max()], rtol=0, atol=1.0e-10 * np.ptp(z))
            or np.any(np.diff(z[ids]) <= 0)
        ):
            raise ValueError("Expected distinct wall nodes spanning the complete annulus height.")
        walls.append((total, ids, wall, sign * radius))
        total += 3 * len(ids)
    if total > 2 * max_free_dofs:
        raise ValueError("Shell coupling exceeds the dense system size limit.")
    stiffness = np.zeros((total, total))
    B = np.zeros((len(free), total))
    fixed = []
    for start, ids, wall, side in walls:
        fixed.extend([start + 2, start + 3 * len(ids) - 1])
        for i, h in enumerate(np.diff(z[ids])):
            k, trace = wall._segment(h, harmonic)
            cell = slice(start + 3 * i, start + 3 * i + 6)
            stiffness[cell, cell] += k
            B[ids[i : i + 2], cell] += side * trace
    for component in (0, 1):
        base = [start + component for start, *_ in walls]
        stiffness[np.ix_(base, base)] += K
    active = np.delete(np.arange(total), fixed)
    B = B[:, active]
    mass, recovery = condense_massless_structure(stiffness[np.ix_(active, active)], B, C)
    basis = solve_dense_modes(A, mass, modes=count)
    response = recovery @ basis.modes
    lhs = A @ basis.modes
    rhs = (C @ basis.modes + B @ response) * basis.eigenvalues
    residuals = np.linalg.norm(lhs - rhs, axis=0) / np.linalg.norm(lhs, axis=0)
    if not np.isfinite(residuals).all() or np.max(residuals) > 1.0e-8:
        raise ValueError("Reconstructed wet modes fail pressure equilibrium.")
    p = np.empty_like(basis.modes)
    p[free] = basis.modes
    return WetModes(
        ModalBasis(basis.eigenvalues, p, basis.residual_norms, basis.metadata), response, residuals
    )
