# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Lumped inertia for flat Q1 shells and the fixed-axis verification path."""
import numpy as np
import ufl
from dolfinx import fem

from ..state import second_order_state
from .explicit import central_difference


def _shell_inertia(shell, density):
    """Return mixed-space diagonal and Cartesian DOFs, in scalar space order."""
    from ..backends._compiled_forms import compile_integral
    W = shell.state.function_space
    h = shell.section.thickness
    mass = np.zeros_like(shell.state.x.array)
    groups = []
    for part, factor in enumerate((1., h*h/12)):
        axes = []
        for axis in range(3):
            V, indices = W.sub(part).sub(axis).collapse()
            ids = np.asarray(indices).ravel()
            weights = fem.assemble_vector(compile_integral(ufl.TestFunction(V)*ufl.dx, V))
            mass[ids] = density*h*factor*weights.array
            axes.append(ids)
        groups.append(np.column_stack(axes))
    if not np.all(np.isfinite(mass) & (mass > 0.)):
        raise ValueError("Require positive Q1 weights.")
    return mass, *groups


class PlanarShellDynamics:
    """Zero initial state, zero supports, conservative tool work and one tilt axis."""

    def __init__(self, shell, external_work, *, density, fixed, damping=0.):
        W = shell.state.function_space
        domain = W.mesh
        if (domain.comm.size != 1 or domain.topology.cell_name() != "quadrilateral"
                or shell._local_translation is not None or shell.reference_maps is not None
                or getattr(shell, "_stage_face_history", None) is not None):
            raise ValueError("Expected serial flat Q1 shell without history-dependent tools.")
        if shell.accepted_time != 0 or np.any(shell.state.x.array):
            raise ValueError("Start the shell at rest with no initial displacement.")
        if not np.isfinite([density, damping]).all() or density <= 0 or damping < 0:
            raise ValueError("Expected positive density and nonnegative damping.")
        self.shell = shell
        self.damping = damping
        self.dissipation = 0.
        self.mass, _, spin = _shell_inertia(shell, density)
        self.free = np.ones(self.mass.shape, dtype=bool)
        fixed = np.asarray(fixed)
        if fixed.dtype.kind not in "iu" or fixed.ndim != 1 or np.any(fixed < 0) or np.any(fixed >= self.mass.size):
            raise ValueError("Expected fixed DOF indices.")
        self.free[fixed] = False
        self.rotations = np.zeros_like(self.free)
        self.rotations[spin] = True
        axes = np.flatnonzero(self.free[spin].any(axis=0)).tolist()
        if axes not in ([0], [1]):
            raise ValueError("Require one in-plane rotation axis and positive Q1 weights.")
        self.residual = fem.form(shell.residual - external_work)
        self._work = external_work
        self.integrator = central_difference(state=second_order_state(W), mass=self.free/self.mass)
        self.force = fem.assemble_vector(self.residual).array.copy()
        if not np.isfinite(self.force).all() or np.any(self.force[self.free]):
            raise ValueError("Start with zero free residual.")
        self._revision = shell._revision

    def _check_current(self):
        if self.shell._revision != self._revision or not np.array_equal(
                self.shell.state.x.array, self.integrator.state.u.x.array):
            raise RuntimeError("Shell state changed outside the dynamics integrator.")

    def initial_tangent_screen(self, *, dt, safety_factor=.8):
        """Probe the current tool position at rest; do not commit a material step.

        The derivative includes only the contact branch active at the probe.
        For a unilateral tool, check both sides of first touch. No automatic
        step selection or stability guarantee for subsequent softening.
        """
        from .stability import _frozen_tangent_screen
        self._check_current()
        shell = self.shell
        if shell.accepted_time != 0 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Probe the initial state with a positive finite increment.")
        try:
            shell.refresh(time=dt, dt=dt)
            tangent = fem.form(shell._equilibrium_forms(self._work)[1])
            matrix = fem.assemble_matrix(tangent)
            return _frozen_tangent_screen(matrix.to_scipy(), self.mass, self.free,
                                          safety_factor=safety_factor)
        finally:
            shell.section.rollback()

    def check_release(self, *, work, force_scale, length):
        """Check end equilibrium only; loading-rate convergence is a separate test."""
        self._check_current()
        scales = np.asarray([work, force_scale, length, force_scale*length])
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Require positive finite work, force and length scales.")
        if self.shell.accepted_time <= 0 or not np.array_equal(
                fem.assemble_vector(self.residual).array, self.force):
            raise RuntimeError("Check the accepted load before removing the tool.")
        ratios = (
            self.kinetic/work,
            np.linalg.norm(self.force[self.free & ~self.rotations])/force_scale,
            np.linalg.norm(self.force[self.free & self.rotations])/(force_scale*length),
        )
        if not np.all(np.less(ratios, (1.e-4, 1.e-3, 1.e-3))):
            raise ValueError(f"Shell not equilibrated: kinetic, force, moment ratios {ratios}")
        return tuple(map(float, ratios))

    @property
    def kinetic(self):
        return .5*float(self.mass @ self.integrator.state.v.x.array**2)

    def advance(self, dt):
        """Caller updates tool position first. Only accept a complete finite trial."""
        self._check_current()
        shell = self.shell
        t = shell.accepted_time + dt
        if not np.isfinite(t) or t <= shell.accepted_time:
            raise ValueError("Require a positive finite time increment that advances time.")
        method = self.integrator
        s = method.state
        method.predict_displacement(dt)
        method.update_midstep_velocity(dt)
        shell.state.x.array[:] = s.u_next.x.array
        try:
            shell.refresh(time=t, dt=dt)
            residual = fem.assemble_vector(self.residual)
            method.solve_acceleration(residual)
            # Solve a_new = -R/M - c*(v_mid + dt/2*a_new) diagonally.
            a = s.a_next.x.array
            a[:] = (a - self.damping*s.v_mid.x.array)/(1 + self.damping*dt/2)
            method.update_velocity(dt)
            if not all(np.isfinite(v).all() for v in (
                    residual.array, a, s.v_next.x.array, s.u_next.x.array)):
                raise ValueError("Non-finite explicit shell trial.")
            loss = self.damping*dt*float(self.mass @ s.v_mid.x.array**2)
            if not np.isfinite(self.dissipation + loss):
                raise ValueError("Non-finite dissipation.")
            shell._accept_current(t)
        except Exception:
            shell.state.x.array[:] = shell._accepted_state.x.array
            shell.section.rollback()
            raise
        self._revision = shell._revision
        method.advance_state()
        self.force = residual.array.copy()
        self.dissipation += loss
