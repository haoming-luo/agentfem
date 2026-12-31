# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Translation-only point against a circular or faceted inner wall.

The bodies translate freely with independent masses. No rotation, elasticity
of the bodies, or storage of tangential slip. Friction is regularized by
the relative sliding speed, not a displacement spring. All units coherent.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .._dynamics_generalized import _vector
from ..dynamics import _positive_integer


@dataclass(frozen=True, kw_only=True)
class RadialStop:
    """Circular internal penalty with optional inscribed regular polygon.

    The polygon's first vertex lies at phase radians from +X. At a corner
    the reaction follows the corner-to-point vector; its magnitude still
    uses the most violated supporting plane. This is a penalty profile,
    not Euclidean nearest-point projection.
    """

    radius: float
    stiffness: float
    friction: float = 0.0
    slip_speed: float = 1.0
    facets: int | None = None
    phase: float = np.pi / 2

    def __post_init__(self):
        for x in (
            self.radius,
            self.stiffness,
            self.slip_speed,
            self.friction,
            self.phase,
        ):
            if (
                np.ndim(x)
                or np.asarray(x).dtype.kind not in "ifu"
                or not np.isfinite(x)
            ):
                raise ValueError("Finite real contact parameters required.")
        if min(self.radius, self.stiffness, self.slip_speed) <= 0 or self.friction < 0:
            raise ValueError(
                "Positive radius, stiffness and slip speed, nonnegative friction required."
            )
        if (
            self.facets is not None
            and _positive_integer(self.facets, name="facets") < 3
        ):
            raise ValueError("At least three facets required.")

    @cached_property
    def _sides(self):
        angle = self.phase - (np.arange(self.facets) + 0.5) * (2 * np.pi / self.facets)
        return (
            np.column_stack([np.cos(angle), np.sin(angle)]),
            self.radius * np.cos(np.pi / self.facets),
            self.radius * np.sin(np.pi / self.facets),
        )

    def _frame(self, r):
        if self.facets is None:
            distance = np.linalg.norm(r)
            n = r / distance if distance else np.array([1.0, 0.0])
            return n, distance - self.radius
        outward, apothem, half_edge = self._sides
        projection = outward @ r
        side = np.argmax(projection)
        n = outward[side]
        closure = projection[side] - apothem
        along = np.array([-n[1], n[0]])
        offset = r @ along
        if closure > 0 and abs(offset) > half_edge:
            corner = apothem * n + np.copysign(half_edge, offset) * along
            n = (r - corner) / np.linalg.norm(r - corner)
        return n, closure

    def _trial(self, r, velocity):
        n, gap = self._frame(r)
        tangent = np.array([-n[1], n[0]])
        s = np.clip(velocity @ tangent / self.slip_speed, -1.0, 1.0)
        normal = self.stiffness * max(gap, 0.0)
        shear = self.friction * normal * s * (2 - abs(s))
        return normal * n + shear * tangent, normal, shear, s


@dataclass(frozen=True)
class RadialHistory:
    """[wall x,y, point x,y] displacements/velocities including t=0.

    Forces are raw scalar contact values (before any orientation change).
    Newmark audit columns per increment: t, orientation sign, raw midpoint
    Fx,Fy, raw endpoint Fx,Fy, regularized slip ratio, normalized balance
    error, algebraic branch fallback indicator. Explicit audit is None.
    """

    times: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    normal_force: np.ndarray
    shear_force: np.ndarray
    audit: np.ndarray | None


@dataclass
class _PairResidual:
    state: object
    stop: RadialStop
    offset: np.ndarray

    def assemble_vector(self):
        c, p = self.state.u.x.array.reshape(2, 2)
        vc, vp = self.state.v_mid.x.array.reshape(2, 2)
        raw, self.normal, self.shear, _ = self.stop._trial(self.offset + p - c, vp - vc)
        return np.concatenate([-raw, raw])


def _branch(stop, r0, free, h, compliance, axis, first):
    """Mass predictor for an explicitly requested signed component convention."""
    guess = free.copy()
    for _ in range(32):
        force, _, _, ratio = stop._trial(r0 + h * guess, guess)
        sign = -1.0 if force[axis] * first < 0 else 1.0
        corrected = free - sign * compliance * force
        if np.linalg.norm(corrected - guess) < 1e-10 * max(
            stop.slip_speed, np.linalg.norm(free)
        ):
            if sign < 0 and abs(ratio) != 1:
                raise ArithmeticError(
                    "Reversed sliding requires a saturated friction branch."
                )
            return sign, ratio, False
        guess = corrected
    # Use the positive monotone root and verify orientation after solving.
    return 1.0, 0.0, True


def radial_response(
    *,
    stop,
    masses,
    offset,
    point_velocity,
    wall_velocity=(0.0, 0.0),
    method,
    dt,
    steps,
    orientation_axis=None,
    simpson=False,
    solver_options=None,
):
    """Integrate an isolated translating pair from a non-penetrating state.

    masses=(wall, point); offset=initial point position relative to the wall.
    'central_difference' uses staggered velocity. 'newmark' uses the trial
    displacement increment divided by dt to evaluate sliding speed. Only
    Newmark accepts optional Simpson integration of raw velocity impulses,
    and orientation_axis=0 or 1 to hold the first nonzero component's sign
    in the displacement equation. This last convention is for reproducing
    signed linkage discretizations, NOT a frame-invariant contact default.
    Check step sensitivity, in particular when using orientation_axis.
    """
    from dolfinx import fem, mesh
    from mpi4py import MPI
    from .. import state, time

    if not isinstance(stop, RadialStop):
        raise TypeError("Expected a RadialStop.")
    masses = _vector(masses, "masses", 2)
    offset = _vector(offset, "offset", 2)
    initial = np.r_[
        _vector(wall_velocity, "wall_velocity", 2),
        _vector(point_velocity, "point_velocity", 2),
    ]
    count = _positive_integer(steps, name="steps")
    if (
        np.ndim(dt)
        or np.asarray(dt).dtype.kind not in "ifu"
        or not np.isfinite(dt)
        or dt <= 0
        or min(masses) <= 0
    ):
        raise ValueError("Positive finite dt and masses required.")
    if stop._frame(offset)[1] > 0:
        raise ValueError("The initial point must lie inside the wall.")
    if method not in ("newmark", "central_difference"):
        raise ValueError("Choose newmark or central_difference.")
    if orientation_axis is not None and (
        type(orientation_axis) is not int or orientation_axis not in (0, 1)
    ):
        raise ValueError("Choose orientation_axis=0, 1 or None.")
    if not isinstance(simpson, bool):
        raise ValueError("simpson must be boolean.")
    if method == "newmark" and stop.facets is not None:
        raise ValueError("Newmark supports only the smooth circular stop.")
    if method == "central_difference" and (
        orientation_axis is not None or simpson or solver_options is not None
    ):
        raise ValueError("Linkage options and solver_options require Newmark.")
    clock = np.arange(count + 1) * dt
    history = np.zeros((count + 1, 10))
    history[0, 4:8] = initial
    # Four generalized translation coordinates, no spatial discretization.
    V = fem.functionspace(mesh.create_unit_interval(MPI.COMM_SELF, 1), ("DG", 0, (4,)))
    audit = None
    if method == "central_difference":
        motion = state.second_order_state(V)
        motion.v.x.array[:] = motion.v_mid.x.array[:] = initial
        residual = _PairResidual(motion, stop, offset)
        step = time.explicit.central_difference(
            state=motion, mass=np.repeat(1 / masses, 2)
        )
        for i in range(1, count + 1):
            step.step(dt, time=clock[i], residual_operator=residual)
            history[i] = [
                *motion.u.x.array,
                *motion.v.x.array,
                residual.normal,
                residual.shear,
            ]
    else:
        audit = _implicit(
            V,
            stop,
            offset,
            masses,
            dt,
            history,
            orientation_axis,
            simpson,
            solver_options,
        )
    if not np.isfinite(history).all() or (
        audit is not None and not np.isfinite(audit).all()
    ):
        raise FloatingPointError("Non-finite radial contact response.")
    return RadialHistory(
        clock, history[:, :4], history[:, 4:8], history[:, 8], history[:, 9], audit
    )


def _implicit(V, stop, offset, masses, h, history, axis, simpson, solver_options):
    import ufl
    from dolfinx import fem
    from .. import operators, time

    q = fem.Function(V)
    v0 = fem.Function(V)
    v0.x.array[:] = history[0, 4:8]
    test = ufl.TestFunction(V)
    m = np.repeat(masses, 2)
    inertia = ufl.elem_mult(ufl.as_vector(m), ufl.TrialFunction(V))
    mass = operators.from_ufl(
        ufl.dot(inertia, test) * ufl.dx, name="translational_mass"
    )
    r = ufl.as_vector([offset[j] + q[j + 2] - q[j] for j in range(2)])
    # Clamp before sqrt: at the centre the contact force is identically
    # zero, but differentiating an unclamped norm would still divide by zero.
    distance = ufl.sqrt(ufl.max_value(ufl.dot(r, r), (stop.radius * 1e-14) ** 2))
    n = r / distance
    tangent = ufl.as_vector([-n[1], n[0]])
    force = stop.stiffness * ufl.max_value(distance - stop.radius, 0.0)

    # Eliminate tangential force by inverting the monotone branch of
    # slip + eta * Oden(slip / epsilon) = free; use a stable quadratic root.
    cell = V.mesh
    predictor = fem.Constant(cell, v0.x.array[2:] - v0.x.array[:2])
    orientation = fem.Constant(cell, 1.0)
    saturated = fem.Constant(cell, 0.0)
    free = ufl.dot(predictor, tangent)
    compliance = 0.25 * h * np.sum(1 / masses)
    eta = compliance * stop.friction * force
    epsilon = stop.slip_speed
    discriminant = (epsilon + 2 * eta) ** 2 - 4 * eta * abs(free)
    regular = (
        2 * free / (epsilon + 2 * eta + ufl.sqrt(ufl.max_value(discriminant, 0.0)))
    )
    ratio = ufl.conditional(ufl.le(abs(free), epsilon + eta), regular, ufl.sign(free))
    ratio = ufl.conditional(ufl.lt(orientation, 0.0), saturated, ratio)
    reaction = (
        orientation * force * (n + stop.friction * ratio * (2 - abs(ratio)) * tangent)
    )
    jump = ufl.as_vector([test[j + 2] - test[j] for j in range(2)])
    residual = operators.from_ufl(
        ufl.dot(reaction, jump) * ufl.dx, name="radial", role="residual"
    )
    count = len(history) - 1
    step = time.nonlinear_newmark(
        q,
        mass=mass,
        residual=residual,
        dt=h,
        steps=count,
        initial_velocity=v0,
        solver_options=solver_options,
    )
    audit = np.zeros((count, 9))
    old_force = np.zeros(2)
    first = 0.0
    motion = step.state
    try:
        for i in range(1, count + 1):
            r0 = offset + history[i - 1, 2:4] - history[i - 1, :2]
            old_speed = motion.v.x.array.copy()
            free_velocity = old_speed + 0.25 * h * motion.a.x.array
            predictor.value = free_velocity[2:] - free_velocity[:2]
            sign, guess, fallback = 1.0, 0.0, False
            if axis is not None:
                sign, guess, fallback = _branch(
                    stop, r0, predictor.value, h, compliance, axis, first
                )
            orientation.value = sign
            saturated.value = guess
            step.run(until_step=i)
            c, p = motion.u.x.array.reshape(2, 2)
            r1 = offset + p - c
            speed = (r1 - r0) / h
            end, fn, ft, slip = stop._trial(r1, speed)
            mid = stop._trial(0.5 * (r0 + r1), speed)[0]
            if axis is not None:
                if first == 0:
                    first = end[axis]
                if sign * end[axis] * first < 0 or (sign < 0 and slip != guess):
                    raise ArithmeticError(f"Inconsistent contact branch at step {i}.")
            balance = m * motion.a.x.array - sign * np.r_[end, -end]
            error = max(np.linalg.norm(balance[:2]), np.linalg.norm(balance[2:])) / max(
                1.0, np.linalg.norm(end)
            )
            if error > 1e-6:
                raise ArithmeticError(f"Step {i}: relative force residual {error}")
            if simpson:
                impulse = h * (old_force + 4 * mid + end) / 6
                motion.v.x.array[:] = old_speed + np.r_[impulse, -impulse] / m
            old_force = end
            audit[i - 1] = [i * h, sign, *mid, *end, slip, error, fallback]
            history[i] = [*motion.u.x.array, *motion.v.x.array, fn, ft]
    finally:
        step.close()
    return audit
