# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Spatial angular momentum for a flat, initially stationary Q1 shell."""
import numpy as np
from dolfinx import fem
from scipy.spatial.transform import Rotation

from ..state import second_order_state
from ._scaled_inertia import FixedScaledInertia
from ._shell_dynamics import _shell_inertia
from .explicit import central_difference
from .mass_scaling import FixedMassScaling
from .stability import (
    ExplicitStabilityContribution, _frozen_tangent_screen, combine_explicit_stability,
)


def _compose(theta, increment):
    """Spatial (left) update. Never interpolate across the log branch cut."""
    updated = (Rotation.from_rotvec(increment) * Rotation.from_rotvec(theta)).as_rotvec()
    if (np.any(np.linalg.norm(increment, axis=1) >= np.pi)
            or np.any(np.linalg.norm(updated - theta, axis=1) >= np.pi)
            or np.any(np.linalg.norm(updated, axis=1) >= np.pi - 1.e-10)):
        raise ValueError("Rotation leaves the single Q1 rotation-vector chart.")
    return updated


def _moment(theta, dual):
    """Conserve virtual work: Q_theta=J_left(theta)^T M_spatial."""
    r2 = np.einsum("ij,ij->i", theta, theta)
    large = r2 > 1.e-6
    half = .5*np.sqrt(r2[large])
    c = 1/12 + r2/720 + r2*r2/30240
    c[large] = (1 - half/np.tan(half))/r2[large]
    cross = np.cross(theta, dual)
    return dual + .5*cross + c[:, None]*np.cross(theta, cross)


class SpatialInertia:
    """Row sums of rho*h and rho*h³/12. Use the latter also for numerical drill.

    The resulting isotropic nodal rotor has L=J*omega in the spatial frame.
    Report its artificial normal component separately from the two physical
    director components. This is not the polar inertia of an in-plane disc.
    """

    def __init__(self, shell, density, bcs, scaling):
        physical, self.u, self.r = _shell_inertia(shell, density)
        self.free = np.ones(len(physical), dtype=bool)
        for bc in bcs:
            values = np.zeros_like(physical)
            bc.set(values)
            if np.any(values):
                raise ValueError("Explicit shell supports must be fixed at zero.")
            self.free[bc.dof_indices()[0]] = False
        # A single free Cartesian axis forms a subgroup. Two axes do not.
        if np.any(self.free[self.r].sum(axis=1) == 2):
            raise ValueError("Fix all, none or two rotational components per node.")
        if not self.free.any():
            raise ValueError("An explicit shell needs free degrees of freedom.")
        if scaling is None:
            scaling = FixedMassScaling(1., 0.)
        if not isinstance(scaling, FixedMassScaling) or scaling.factor.ndim:
            raise ValueError("Expected uniform time.FixedMassScaling for a shell.")
        self.factor = float(scaling.factor)
        if self.factor > 1 + scaling.maximum_added_mass_ratio:
            raise ValueError("Shell inertia exceeds the added mass budget.")
        self.scaled = FixedScaledInertia(physical[self.u].ravel(), factor=self.factor)
        self.mass = physical*self.factor
        self.method = central_difference(
            state=second_order_state(shell.state.function_space), mass=self.free/self.mass)

    def screen(self, shell, contacts, dt, density):
        """Rest tangent plus the full local spring budget, even before touchdown.

        With nonnegative Q1 shapes, Jensen bounds the integrated squared
        face displacement by its lumped nodal sum. Translation and rotation
        contribute 1 + (h/2)^2/(h²/12) = 4. Includes the Coulomb cap slope.
        Not a bound on future prestress, changing normals or facet switches.
        """
        try:
            shell.refresh(time=dt, dt=dt)
            from ..backends._compiled_forms import compile_integral
            stiffness = fem.assemble_matrix(compile_integral(shell.jacobian, shell.state.function_space))
            base = _frozen_tangent_screen(stiffness.to_scipy(), self.mass, self.free)
        finally:
            shell.section.rollback()
        terms = list(base.contributions)
        for name, face in contacts.items():
            k = face.pair.law.penalty
            friction = face.pair.friction
            if friction is not None:
                k = k*(1 + friction.coefficient) + friction.tangential_penalty
            terms.append(ExplicitStabilityContribution.from_spectral_bound(
                "contact:"+name, 4*k/(density*shell.section.thickness*self.factor),
                method="nominal_face_frozen_normal_all_points"))
        estimate = combine_explicit_stability(terms, safety_factor=.8)
        if dt > estimate.selected:
            raise ValueError(f"Explicit shell dt={dt:g} exceeds initial screen "
                             f"{estimate.selected:g} ({estimate.controller}).")
        return estimate

    def predict(self, dt):
        s = self.method.state
        self.method.predict_displacement(dt)
        self.method.update_midstep_velocity(dt)
        s.u_next.x.array[self.r] = _compose(s.u.x.array[self.r], dt*s.v_mid.x.array[self.r])
        return s.u_next.x.array

    def spatial(self, configuration, force):
        force[self.r] = _moment(configuration[self.r], force[self.r])
        return force

    def energy(self, configuration, velocity):
        twice = self.mass * velocity**2
        d = Rotation.from_rotvec(configuration[self.r]).as_matrix()[:, :, 2]
        drill = np.einsum("ij,ij->i", velocity[self.r], d)
        return dict(kinetic=.5*float(twice.sum()),
                    rotational_kinetic=.5*float(twice[self.r].sum()),
                    drill_kinetic=.5*float(self.mass[self.r[:, 0]] @ drill**2))
