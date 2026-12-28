# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Serial planar Hermite beam kinematics and pressure resultants on line ends."""

import numpy as np
import ufl
from dolfinx import fem

from ..constitutive.quadrature import _cell_expression
from .beam import _beam_basis


def _pair(field, axes):
    return ufl.as_vector([ufl.dot(field, axis) for axis in axes])


def _perp(v):
    return ufl.as_vector([-v[1], v[0]])


class PlanarBeam:
    """Small-strain beam in a fixed plane, with finite chord rotation.

    Rows of frame: reference tangent, transverse axis, plane normal. Keep
    only in-plane translations and rotation about the normal unconstrained.
    The reference-chord formulation is total and uses the principal angle.
    The incremental formulation stores local strains at accepted stations.
    No material nonlinearity or pressure patch stiffness is implied.
    """

    def __init__(self, field, *, frame, axial_rigidity, bending_rigidity,
                 formulation="total", transport="rigid"):
        u, v = field.value, field.test
        basis, domain = _beam_basis(u, v, frame)
        mesh = u.function_space.mesh
        if mesh.comm.size != 1:
            raise ValueError("Planar beam history currently requires a serial mesh.")
        EA, EI = float(axial_rigidity), float(bending_rigidity)
        if not np.isfinite([EA, EI]).all() or min(EA, EI) <= 0.:
            raise ValueError("Require positive finite axial and bending rigidities.")
        if formulation not in ("total", "incremental") or transport not in ("rigid", "incremental"):
            raise ValueError("Unknown planar beam formulation or pressure transport.")
        if formulation == "total" and transport != "rigid":
            raise ValueError("Incremental area transport needs incremental kinematics.")
        self._u = u
        self._updates = []
        self.previous = u.copy()
        self._fraction = fem.Constant(mesh, .5)
        self._axis = tuple(map(ufl.as_vector, basis))
        t, e, normal = self._axis
        self._test = _pair(ufl.as_vector([v[i] for i in range(3)]), (t, e))

        def ds(z):
            return ufl.dot(ufl.grad(z), t)

        def angle(z):
            return ufl.dot(ufl.as_vector([z[i] for i in range(3, 6)]), normal)

        def chord(z):
            xyz = ufl.as_vector([z[i] for i in range(3)])
            return ufl.as_vector([1., 0.]) + _pair(ds(xyz), (t, e))

        q = chord(u)
        h = ufl.CellDiameter(domain)
        mid = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": 0})
        theta = angle(u)
        norm2 = ufl.dot(q, q)
        if formulation == "total":
            relative = theta - ufl.atan2(q[1], q[0])
            density = .5*(EA*(ufl.sqrt(norm2)-1.)**2
                          + EI*(ds(theta)**2 + 12.*(relative/h)**2))
            self.internal = ufl.algorithms.expand_derivatives(ufl.derivative(density*mid, u, v))
        else:
            last = chord(self.previous)
            dq = q-last
            a = self._fraction
            director = last+a*dq
            size2 = ufl.dot(director, director)
            rotation = theta-angle(self.previous)
            turn = ufl.dot(_perp(director), dq)/size2
            increase = ufl.as_vector([ufl.dot(director, dq)/size2,
                                      ds(rotation)/ufl.sqrt(size2),
                                      (rotation-turn)/(h*ufl.sqrt(size2))])
            modes = fem.Function(fem.functionspace(mesh, ("DG", 0, (3,))))
            strain = modes+increase
            self._track(modes, strain)
            dv = ds(self._test)
            dphi = ufl.dot(_perp(q), dv)/norm2
            self.internal = (EA*strain[0]*ufl.dot(q, dv)/ufl.sqrt(norm2)
                             + EI*(strain[1]*ds(angle(v)) +
                                   12.*strain[2]*(angle(v)-dphi)/h))*mid

        # Oriented area in the initial tangent/transverse frame. The default
        # exact rotation is unit preserving. A linearized incremental update
        # is a distinct, step-dependent approximation, never a physical stretch law.
        self.area_map = ufl.as_vector([ufl.cos(theta), ufl.sin(theta)])
        if transport == "incremental":
            vector = fem.Function(fem.functionspace(mesh, ("Lagrange", 1, (2,))))
            vector.x.array[::2] = 1.
            denom = 1.+(a*rotation)**2
            self.area_map = ((1.-a*(1.-a)*rotation**2)*vector+rotation*_perp(vector))/denom
            self._track(vector, self.area_map)
        self.formulation = formulation
        self.transport = transport

    def _track(self, field, expression):
        points = field.function_space.element.interpolation_points
        self._updates.append((field, field.copy(), _cell_expression(expression, points)))

    def integration(self, rule):
        """Set the next strain and incremental surface evaluation configuration."""
        if self.formulation != "incremental" or rule not in ("midpoint", "start"):
            raise ValueError("Select midpoint or start on an incremental beam.")
        self._fraction.value = .5 if rule == "midpoint" else 0.

    def pressure_work(self, *, on, pressure, area, normal=(1., 0.)):
        """External virtual work of inward pressure on a centered end patch.

        The initial unit normal is supplied in the beam plane. Area is the
        reference area. This is a condensed load, not a shell or a mass.
        """
        n = np.asarray(normal, dtype=float)
        if n.shape != (2,) or not np.isclose(n@n, 1., rtol=0., atol=1.e-12):
            raise ValueError("Initial in-plane normal must be a unit pair.")
        if not np.isfinite(area) or area <= 0.:
            raise ValueError("Pressure patch area must be positive and finite.")
        if on.domain is not self._u.function_space.mesh:
            raise ValueError("Pressure must act on the same beam.")
        if isinstance(pressure, (int, float)) and not np.isfinite(pressure):
            raise ValueError("Pressure must be finite.")
        oriented = float(n[0])*self.area_map+float(n[1])*_perp(self.area_map)
        return -pressure*float(area)*ufl.dot(oriented, self._test)*on.measure

    def commit(self):
        """Commit converged local modes and orientation together. Never call in Newton."""
        if not np.isfinite(self._u.x.array).all():
            raise ValueError("Non-finite beam configuration.")
        for _, trial, op in self._updates:
            trial.interpolate(op)
            if not np.isfinite(trial.x.array).all():
                raise ValueError("Non-finite beam history.")
        for accepted, trial, _ in self._updates:
            accepted.x.array[:] = trial.x.array
        self.previous.x.array[:] = self._u.x.array
