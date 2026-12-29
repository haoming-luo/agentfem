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
from .mass_scaling import FixedMassScaling, _InitialTangentScaling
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
        self.plan = None
        self._policy = scaling if isinstance(scaling, _InitialTangentScaling) else None
        if self._policy is None and (not isinstance(scaling, FixedMassScaling) or scaling.factor.ndim):
            raise ValueError("Use uniform FixedMassScaling or InitialMassScaling.from_tangent for a shell.")
        self.factor = 1. if self._policy else float(scaling.factor)
        if self.factor > 1 + scaling.maximum_added_mass_ratio:
            raise ValueError("Shell inertia exceeds the added mass budget.")
        self._physical = physical

    def _plan(self, stiffness, springs, physical, policy):
        """One factor per node for all translations and spatial inertias.

        For any positive w and symmetric B, 2|xi xj| <= xi² wj/wi +
        xj² wi/wj proves B <= diag(|B|w / w). Power weights tighten
        the row bounds without relying on convergence to an eigenvector.
        """
        from ._nodal_inertia import plan_nodal_inertia
        from .stability import _absolute_tangent
        B, scale = _absolute_tangent(stiffness, physical, self.free)
        weights = np.ones(B.shape[0])
        for _ in range(3):
            weights = np.maximum(B @ weights, np.finfo(float).eps)
        diagonal = np.zeros_like(physical)
        diagonal[self.free] = scale * (B @ weights) / weights
        mass = physical[self.u[:, 0]]
        # Express rotational bounds in translational units before taking
        # the maximum over the six degrees of freedom at each node.
        row = np.maximum(diagonal[self.u], diagonal[self.r])
        rows = {"initial_shell": mass[:, None]*row}
        for term in springs:
            rows[term.name] = np.broadcast_to(
                mass[:, None]*term.spectral_radius_upper_bound, row.shape)
        plan = plan_nodal_inertia(mass, stiffness_rows=rows, target_increment=policy.target_increment,
                                   safety_factor=policy.safety_factor)
        factors = plan.nodal_factors
        added = float(mass @ (factors-1.) / mass.sum())
        if added > policy.maximum_added_mass_ratio:
            raise ValueError(f"AFM-MASS-BUDGET: initial shell plan needs added mass ratio "
                             f"{added:g}; allowed {policy.maximum_added_mass_ratio:g}.")
        bound = (row.max(axis=1)+sum(t.spectral_radius_upper_bound for t in springs))/factors
        controller = int(np.argmax(bound))
        self.plan = dict(**policy.summary(), scaled_nodes=int((factors>1.).sum()),
                         total_nodes=len(mass), controller_node=controller,
                         max_factor=float(factors.max()), components=list(rows))
        self.factor = factors
        term = ExplicitStabilityContribution.from_spectral_bound(
            "shell_and_tools", float(bound[controller]), method="initial_weighted_row_majorant")
        return combine_explicit_stability((term,), safety_factor=policy.safety_factor)

    def screen(self, shell, contacts, dt, density):
        """Rest tangent plus the full local spring budget, even before touchdown.

        With nonnegative Q1 shapes, Jensen bounds the integrated squared
        face displacement by its lumped nodal sum. Translation and rotation
        contribute 1 + (h/2)^2/(h²/12) = 4. Includes the Coulomb cap slope.
        Not a bound on future prestress, changing normals or facet switches.
        """
        try:
            # Only rate-independent laws can request the screen before dt is known.
            probe = 1. if dt is None else dt
            if self._policy is None or not shell.section._rest_tangent(probe):
                shell.refresh(time=probe, dt=probe)
            from ..backends._compiled_forms import compile_integral
            stiffness = fem.assemble_matrix(compile_integral(shell.jacobian, shell.state.function_space))
            matrix = stiffness.to_scipy()
        finally:
            shell.section.rollback()
        self._springs = {}
        for name, face in contacts.items():
            k = face.pair.law.penalty
            friction = face.pair.friction
            if friction is not None:
                k = k*(1 + friction.coefficient) + friction.tangential_penalty
            if face.pair.thickness_mode == "isochoric":
                # B includes the dependence of offset on the area change.
                # Assemble only for stability review, never per increment.
                import ufl
                V = shell.state.function_space
                test = ufl.derivative(face.face, shell.state, ufl.TestFunction(V))
                trial = ufl.derivative(face.face, shell.state, ufl.TrialFunction(V))
                gram = compile_integral(ufl.inner(test, trial)*face.measure, V)
                self._springs[name] = k, gram
            else:
                self._springs[name] = 4*k/(density*shell.section.thickness), None
        terms = self._spring_terms(self.factor)
        if self._policy is None:
            self.mass = self._physical*self.factor
            base = _frozen_tangent_screen(matrix, self.mass, self.free)
            estimate = combine_explicit_stability([*base.contributions, *terms], safety_factor=.8)
        else:
            estimate = self._plan(matrix, terms, self._physical, self._policy)
            self.mass = self._physical.copy()
            self.mass[self.u] *= self.factor[:, None]
            self.mass[self.r] *= self.factor[:, None]
        self.scaled = FixedScaledInertia(self._physical[self.u].ravel(), factor=self.factor)
        self.method = central_difference(
            state=second_order_state(shell.state.function_space), mass=self.free/self.mass)
        if dt is not None and dt > estimate.selected:
            raise ValueError(f"Explicit shell dt={dt!r} exceeds initial screen "
                             f"{estimate.selected!r} ({estimate.controller}).")
        return estimate

    def _spring_terms(self, factor, chart=1.):
        """Screen all possible contact points, including constrained nodes.

        With frozen local response norm <= k, the norm of B^T K B in
        mass coordinates is bounded by k times that of the surface Gram
        matrix. Include the chart change for the differentiated offset.
        """
        from .stability import _singular_tangent_bound

        terms = []
        for key, (bound, gram) in self._springs.items():
            method = "nominal_face_frozen_normal_all_points"
            if gram is not None:
                matrix = fem.assemble_matrix(gram)
                bound *= chart**2 * _singular_tangent_bound(
                    matrix.to_scipy(), self._physical, np.ones_like(self.free))
                method = "isochoric_face_frozen_gram_all_points"
            terms.append(ExplicitStabilityContribution.from_spectral_bound(
                "contact:"+key, bound/factor, method=method))
        return terms

    def recheck(self, shell, safety):
        """Frozen rotation map and normals. No rate or moving-normal terms."""
        from ..backends._compiled_forms import compile_integral
        from .stability import _singular_tangent_bound

        space = shell.state.function_space
        stiffness = fem.assemble_matrix(compile_integral(shell.jacobian, space))
        body = _singular_tangent_bound(stiffness.to_scipy(), self.mass, self.free)
        # Congruence by the inverse left Jacobian; inertia is isotropic
        # within each rotor. Axis-constrained nodes rotate along that axis.
        theta = shell.state.x.array[self.r]
        angle = np.linalg.norm(theta, axis=1).max()
        chart = 1. / np.sinc(angle/(2*np.pi))
        term = ExplicitStabilityContribution.from_spectral_bound(
            "accepted_shell", body * chart**2, method="frozen_chart_singular_bound")
        terms = self._spring_terms(float(np.min(self.factor)), chart)
        return combine_explicit_stability([term, *terms], safety_factor=safety)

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
