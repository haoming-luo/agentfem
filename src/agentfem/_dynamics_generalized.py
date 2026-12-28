# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Finite-dimensional second-order systems on the existing transient integrators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _vector(values, name, size=None):
    from .dynamics import _one_dimensional

    if np.asarray(values).dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numbers.")
    result = _one_dimensional(np.atleast_1d(values), name=name)
    if size is not None and result.size != size:
        raise ValueError(f"{name} must have {size} values.")
    return result.copy()


@dataclass(frozen=True, kw_only=True)
class UnilateralStop:
    """Fixed signed rows mapping generalized displacements to normal closure and slip.

    Positive normal @ u closes the gap. A negative gap gives preload. The
    optional normal yield force caps compression with permanent indentation.
    Tangential motion starts from zero elastic slip at the initial position.
    Use a scalar PenaltyCoulombFrictionLaw for force versus slip (not traction).
    Tangential damping is added to elastic force inside the friction cap.
    """

    normal: object
    stiffness: float
    gap: float = 0.0
    yield_force: float | None = None
    tangent: object | None = None
    friction: object | None = None
    tangential_damping: float = 0.0

    def __post_init__(self):
        from .boundary_models import PenaltyCoulombFrictionLaw

        normal = _vector(self.normal, "normal")
        scalars = (self.stiffness, self.gap, self.tangential_damping)
        if self.yield_force is not None:
            scalars += (self.yield_force,)
        if any(
            np.ndim(x) or np.asarray(x).dtype.kind not in "iuf" or not np.isfinite(x)
            for x in scalars
        ):
            raise ValueError("Stop properties must be finite real scalars.")
        if not np.any(normal) or self.stiffness <= 0 or self.tangential_damping < 0:
            raise ValueError(
                "Require a nonzero normal, positive stiffness, finite gap and nonnegative damping."
            )
        object.__setattr__(self, "normal", tuple(normal))
        if self.yield_force is not None and self.yield_force <= 0:
            raise ValueError("yield_force must be positive and finite.")
        if self.friction is None:
            if self.tangent is not None or self.tangential_damping:
                raise ValueError("Tangential contact requires friction.")
        else:
            if not isinstance(self.friction, PenaltyCoulombFrictionLaw) or np.ndim(
                self.friction.tangential_penalty
            ):
                raise ValueError("Use a scalar PenaltyCoulombFrictionLaw.")
            tangent = _vector(self.tangent, "tangent", len(normal))
            if not np.any(tangent):
                raise ValueError("Require a nonzero tangent.")
            object.__setattr__(self, "tangent", tuple(tangent))

    def _trial(self, q, dq, velocity, old):
        import ufl

        n = ufl.as_vector(self.normal)
        closure = ufl.dot(n, q) - self.gap
        indent = old[0]
        normal = self.stiffness * ufl.max_value(closure - indent, 0.0)
        if self.yield_force is not None:
            normal = ufl.min_value(self.yield_force, normal)
            indent = ufl.max_value(indent, closure - self.yield_force / self.stiffness)
        force = normal * n
        shear = elastic = ufl.as_ufl(0.0)
        if self.friction is not None:
            t = ufl.as_vector(self.tangent)
            project = self.friction.planar_trial
            elastic = project(
                accepted_shear=old[1], tangential_increment=ufl.dot(t, dq), pressure=normal
            ).shear
            shear = elastic
            if self.tangential_damping:
                viscous = self.tangential_damping * ufl.dot(t, velocity)
                shear = project(
                    accepted_shear=elastic,
                    pressure=normal,
                    tangential_increment=viscous / self.friction.tangential_penalty,
                ).shear
            force += shear * t
        return force, (indent, elastic, normal, shear)


@dataclass(frozen=True)
class GeneralizedHistory:
    """One row per accepted time, including t=0. Stop columns follow input order."""

    times: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    normal_force: np.ndarray
    shear_force: np.ndarray
    permanent_set: np.ndarray
    block_ends: tuple[int, ...]


@dataclass
class _Residual:
    """Compile once, then assemble live coefficients on one serial DG0 cell."""

    form: object

    def assemble_vector(self):
        from dolfinx import fem

        return fem.assemble_vector(self.form).array.copy()


def generalized_response(
    *,
    mass,
    force,
    dt,
    steps,
    method,
    stiffness=None,
    stops=(),
    initial_position=None,
    initial_velocity=None,
    solver_options=None,
):
    """Solve real diagonal M q'' + K q + stop forces = force(t) in serial.

    Supply one mass and optional nonnegative stiffness per coordinate. A
    single coordinate accepts scalar values. Force is a constant vector or a
    callable sampled on the absolute clock, including t=0. Pass an integer
    step count or a sequence of positive block lengths in increments. State
    continues in memory without duplicating endpoints. Errors abort the call;
    neither partial records nor a disk restart are published.

    'central_difference' uses midpoint friction velocity; check the explicit
    time step against contact stiffness and damping separately. 'newmark'
    uses endpoint velocity, average acceleration and, for stops, a Newton
    corrector. Only the latter accepts solver_options.
    """
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    from . import assembly, operators, problems, state, time
    from .dynamics import _positive_integer

    m = _vector(mass, "mass")
    size = len(m)
    k = np.zeros(size) if stiffness is None else _vector(stiffness, "stiffness", size)
    if (
        np.ndim(dt)
        or np.asarray(dt).dtype.kind not in "iuf"
        or (m <= 0).any()
        or (k < 0).any()
        or not np.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError("Require positive mass and dt, and nonnegative stiffness.")
    if method not in ("central_difference", "newmark"):
        raise ValueError("Choose central_difference or newmark.")
    explicit = method == "central_difference"
    if explicit and np.any(dt * np.sqrt(k / m) >= 2):
        raise ValueError("Explicit step reaches the linear stability limit.")
    lengths = tuple(
        _positive_integer(i, name="steps") for i in np.atleast_1d(np.asarray(steps, dtype=object))
    )
    if not lengths:
        raise ValueError("Specify at least one block.")
    stops = tuple(stops)
    if any(not isinstance(s, UnilateralStop) or len(s.normal) != size for s in stops):
        raise ValueError("Each stop needs one normal coefficient per coordinate.")
    if solver_options is not None:
        from .solvers import NewtonSolverOptions

        if explicit or not stops or not isinstance(solver_options, NewtonSolverOptions):
            raise ValueError("Supply NewtonSolverOptions only for the nonlinear Newmark corrector.")

    def initial(value, name):
        return np.zeros(size) if value is None else _vector(value, name, size)

    def load(t):
        return _vector(force(t) if callable(force) else force, "force", size)

    u0 = initial(initial_position, "initial_position")
    v0 = initial(initial_velocity, "initial_velocity")
    f0 = load(0.0)
    count = sum(lengths)
    clock = np.arange(count + 1) * dt
    # DG0 on a unit interval represents the generalized coordinates exactly;
    # no artificial spatial stiffness, quadrature weights or boundary masses.
    cell = mesh.create_unit_interval(MPI.COMM_SELF, 1)
    V = fem.functionspace(cell, ("DG", 0, (size,)))
    q = fem.Function(V, name="GeneralizedPosition")
    q.x.array[:] = u0
    motion = state.second_order_state(q)
    motion.v.value.x.array[:] = motion.v_mid.value.x.array[:] = v0
    a, b = ufl.TrialFunction(V), ufl.TestFunction(V)
    M = operators.from_ufl(ufl.dot(ufl.elem_mult(ufl.as_vector(m), a), b) * ufl.dx, name="mass")
    K = fem.Constant(cell, k)
    F = fem.Constant(cell, f0)
    internal = ufl.elem_mult(K, q) - F
    previous = fem.Constant(cell, u0)
    dq = q - previous
    # Endpoint velocity v[n+1] = 2 Δq/dt − v[n]; use +v0 on the initial sample.
    offset = fem.Constant(cell, v0)
    velocity = motion.v_mid.value if explicit else 2 * dq / dt + offset
    old = []
    components = []
    for stop in stops:
        old.append(fem.Constant(cell, np.zeros(2)))
        contribution, trial = stop._trial(q, dq, velocity, old[-1])
        internal += contribution
        components.extend(trial)
    residual = operators.from_ufl(ufl.dot(internal, b) * ufl.dx, name="balance", role="residual")
    vector = _Residual(assembly.make_form(residual.expression))
    motion.a.value.x.array[:] = -vector.assemble_vector() / m
    if explicit:
        step = time.explicit.central_difference(state=motion, mass=1 / m)
    elif stops:
        step = time.nonlinear_newmark(
            q,
            mass=M,
            residual=residual,
            dt=dt,
            steps=count,
            initial_velocity=motion.v.value,
            initial_acceleration=motion.a.value,
            solver_options=solver_options,
        )
        motion = step.state
    else:
        step = problems.implicit_dynamics(
            state=motion,
            mass=M,
            dt=dt,
            steps=count,
            progress=False,
            stiffness=operators.from_ufl(
                ufl.dot(ufl.elem_mult(K, a), b) * ufl.dx, name="stiffness"
            ),
            force=operators.from_ufl(ufl.dot(F, b) * ufl.dx, name="force"),
        )

    # Use the same UFL expressions for residual, trial output and commit. No
    # inversion of contact resultants or restriction on the number of stops.
    if stops:
        # Unit cell: a DG0 vector integral is its point value. Bind through
        # the same compiler policy as the balance, not a second expression JIT.
        monitor = fem.functionspace(cell, ("DG", 0, (len(components),)))
        trace = ufl.dot(ufl.as_vector(components), ufl.TestFunction(monitor)) * ufl.dx
        observe = _Residual(assembly.make_form(trace))
    history = np.empty((count + 1, 3, size))
    links = np.empty((count + 1, len(stops), 4))

    def accept(i):
        history[i] = [field.value.x.array for field in (motion.u, motion.v, motion.a)]
        if not np.isfinite(history[i]).all():
            raise FloatingPointError(f"Nonfinite motion at increment {i}.")
        if stops:
            links[i] = observe.assemble_vector().reshape(-1, 4)
            if not np.isfinite(links[i]).all():
                raise FloatingPointError(f"Nonfinite stop response at increment {i}.")
            for store, row in zip(old, links[i]):
                store.value = row[:2]
            previous.value = history[i, 0]
            offset.value = -history[i, 1]

    accept(0)
    index = 0
    try:
        for length in lengths:
            for _ in range(length):
                index += 1
                F.value = load(clock[index])
                if explicit:
                    step.step(dt, time=clock[index], residual_operator=vector)
                else:
                    step.run(until_step=index)
                accept(index)
    finally:
        # A callback may fail between runs while a linear factorization is live.
        if not explicit:
            step.close()
    return GeneralizedHistory(
        clock,
        history[:, 0],
        history[:, 1],
        history[:, 2],
        links[:, :, 2],
        links[:, :, 3],
        links[:, :, 0],
        tuple(map(int, np.cumsum(lengths))),
    )
