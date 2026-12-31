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
    wall_dofs: tuple = ()


_COMPONENTS = ("radial", "tangential", "slope")


def _wall_nodes(V, r, z, side, wall):
    """Match a complete wet trace in increasing z, independent of mesh numbering."""
    from dolfinx import mesh as dmesh

    sign, radius = (-1, r.min()) if side == "inner" else (1, r.max())
    if not np.isclose(wall.radius - sign * wall.thickness / 2, radius, rtol=1.0e-9, atol=0):
        raise ValueError("Fluid boundary must coincide with the wetted face of each shell.")

    def on_wall(x):
        return np.isclose(x[0], radius, rtol=1.0e-10, atol=0)

    ids = np.flatnonzero(on_wall((r, z)))
    ids = ids[np.argsort(z[ids])]
    facets = dmesh.locate_entities_boundary(V.mesh, 1, on_wall)
    if (
        len(ids) < 2
        or len(facets) != len(ids) - 1
        or not np.allclose(z[ids[[0, -1]]], [z.min(), z.max()], rtol=0, atol=1.0e-10 * np.ptp(z))
        or np.any(np.diff(z[ids]) <= 0)
    ):
        raise ValueError("Expected distinct wall nodes spanning the complete annulus height.")
    return ids, sign * radius


class FourierAnnulus:
    """Serial annular fluid harmonic with one or two massless Kirchhoff walls.

    An omitted wall is rigid. Axial wall motion is suppressed by the element;
    rotations and in-plane supports are never inferred from the geometry.
    Wall stations are 'bottom', 'top', or an existing nodal z coordinate.
    """

    def __init__(self, pressure, *, density, sound_speed, harmonic, inner=None, outer=None):
        self._walls = {s: w for s, w in (("inner", inner), ("outer", outer)) if w is not None}
        if not self._walls or not all(isinstance(w, CylindricalShell) for w in self._walls.values()):
            raise TypeError("Specify at least one compliant CylindricalShell.")
        el = pressure.space.ufl_element()
        if el.family_name != "P" or el.discontinuous or el.embedded_superdegree != 1:
            raise ValueError("Shell coupling requires a continuous P1 or Q1 pressure field.")
        self._pressure = pressure
        self._harmonic = harmonic
        self._gradient, self._capacity = fourier_pressure_operators(
            pressure, density=density, sound_speed=sound_speed, harmonic=harmonic
        )
        self._fixed = []
        self._springs = []

    def _points(self, side, at, components):
        if side not in self._walls:
            raise ValueError("Select a compliant wall: " + ", ".join(self._walls))
        if isinstance(at, str):
            if at not in ("bottom", "top"):
                raise ValueError("Use bottom, top or a nodal z coordinate.")
        elif np.ndim(at) or np.asarray(at).dtype.kind not in "iuf" or not np.isfinite(at):
            raise ValueError("Expected a finite nodal z coordinate.")
        names = (components,) if isinstance(components, str) else tuple(components)
        if not names or len(set(names)) != len(names) or not set(names) <= set(_COMPONENTS):
            raise ValueError("Use distinct components: radial, tangential, slope.")
        return [(side, at, name) for name in names]

    def fix(self, wall, *, at, components):
        """Set the specified components to zero; slope denotes -du_radial/dz."""
        self._fixed.extend(self._points(wall, at, components))

    def spring(self, wall, *, at, components, stiffness, to=None):
        """Independent springs to ground or matching components on another wall."""
        if (np.ndim(stiffness) or np.asarray(stiffness).dtype.kind not in "iuf"
                or not np.isfinite(stiffness) or stiffness < 0):
            raise ValueError("Use finite nonnegative spring stiffness.")
        if to is not None and (to not in self._walls or to == wall):
            raise ValueError("A link must connect distinct compliant walls.")
        for point in self._points(wall, at, components):
            self._springs.append((point, to, stiffness))

    def _assemble(self, V, free, limit):
        r, z = V.tabulate_dof_coordinates()[free, :2].T
        traces = {s: _wall_nodes(V, r, z, s, w) for s, w in self._walls.items()}
        size = sum(3 * len(ids) for ids, _ in traces.values())
        if size > 2 * limit:
            raise ValueError("Shell coupling exceeds the dense system size limit.")
        K = np.zeros((size, size))
        B = np.zeros((len(free), size))
        dofs = []
        for side, (ids, normal_radius) in traces.items():
            start = len(dofs)
            dofs.extend((side, float(zi), name) for zi in z[ids] for name in _COMPONENTS)
            for i, h in enumerate(np.diff(z[ids])):
                k, trace = self._walls[side]._segment(h, self._harmonic)
                cell = slice(start + 3 * i, start + 3 * i + 6)
                K[cell, cell] += k
                B[ids[i : i + 2], cell] += normal_radius * trace

        def index(side, at, name):
            station = {"bottom": z.min(), "top": z.max()}.get(at, at)
            matches = [i for i, (w, zi, c) in enumerate(dofs)
                       if w == side and c == name and abs(zi - station) <= 1.e-10 * np.ptp(z)]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {side} wall node at z={station}.")
            return matches[0]

        fixed = {index(*point) for point in self._fixed}
        # n=1 admits one rigid translation per wall (u=-v). Test supports
        # geometrically; a tiny round-off pivot is not a physical support.
        translations = np.array([[float(side == s) * (1, -1, 0)[_COMPONENTS.index(name)]
                                  for s in self._walls] for side, _, name in dofs])
        restraints = [translations[i] for i in fixed]
        for point, other, k in self._springs:
            i = index(*point)
            K[i, i] += k
            row = translations[i]
            if other is not None:
                j = index(other, *point[1:])
                K[j, j] += k
                K[i, j] -= k
                K[j, i] -= k
                row = row - translations[j]
            if k:
                restraints.append(row)
        if self._harmonic == 1 and (
            not restraints or np.linalg.matrix_rank(restraints) < len(self._walls)
        ):
            raise ValueError("Each rigid translation needs support at harmonic one.")
        active = [i for i in range(size) if i not in fixed]
        if not active:
            raise ValueError("No free wall components; use the pressure operators directly.")
        return K[np.ix_(active, active)], B[:, active], tuple(dofs[i] for i in active)

    def solve_modes(self, *, modes=1, max_free_dofs=1024):
        """Condense supported walls and reconstruct both sides of each pressure mode."""
        from . import problems
        from ._modal_search import _dense_step
        from .dynamics import _positive_integer, solve_dense_modes, ModalBasis

        count = _positive_integer(modes, name="modes")
        step = problems.modal_analysis(
            target=self._pressure, stiffness=self._gradient, mass=self._capacity, modes=count
        )
        V, free, A, C = _dense_step(step, max_free_dofs)
        if count > len(free):
            raise ValueError("Too many requested modes for the pressure field.")
        K, B, dofs = self._assemble(V, free, max_free_dofs)
        mass, recovery = condense_massless_structure(K, B, C)
        basis = solve_dense_modes(A, mass, modes=count)
        response = recovery @ basis.modes
        lhs = A @ basis.modes
        rhs = (C @ basis.modes + B @ response) * basis.eigenvalues
        residuals = np.linalg.norm(lhs - rhs, axis=0) / np.linalg.norm(lhs, axis=0)
        if not np.isfinite(residuals).all() or np.max(residuals) > 1.0e-8:
            raise ValueError("Reconstructed wet modes fail pressure equilibrium.")
        p = np.empty_like(basis.modes)
        p[free] = basis.modes
        pressure = ModalBasis(basis.eigenvalues, p, basis.residual_norms, basis.metadata)
        return WetModes(pressure, response, residuals, dofs)


def cylindrical_shell_modes(
    pressure, *, inner, outer, density, sound_speed, harmonic,
    ground_stiffness, link_stiffness=0.0, modes=1, max_free_dofs=1024,
):
    """Compatibility layout: fixed end slopes, two grounded and linked bases."""
    if not all(isinstance(wall, CylindricalShell) for wall in (inner, outer)):
        raise TypeError("Specify inner and outer CylindricalShell sections.")
    if np.shape(ground_stiffness) != (2,):
        raise ValueError("Use two nonnegative base stiffnesses.")
    fluid = FourierAnnulus(pressure, density=density, sound_speed=sound_speed,
                           harmonic=harmonic, inner=inner, outer=outer)
    translations = ("radial", "tangential")
    for side, k in zip(("inner", "outer"), ground_stiffness):
        for end in ("bottom", "top"):
            fluid.fix(side, at=end, components="slope")
        fluid.spring(side, at="bottom", components=translations, stiffness=k)
    fluid.spring("inner", to="outer", at="bottom", components=translations, stiffness=link_stiffness)
    return fluid.solve_modes(modes=modes, max_free_dofs=max_free_dofs)
