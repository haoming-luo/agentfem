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
                accepted_shear=old[1],
                tangential_increment=ufl.dot(t, dq),
                pressure=normal,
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


def _elastic_links(stops, size):
    """Map fixed elastic stops to rows shared by the midpoint schemes."""
    if any(s.friction is not None or s.yield_force is not None for s in stops):
        raise ValueError("Midpoint schemes require elastic, frictionless stops.")
    normals = np.array([s.normal for s in stops]).reshape(-1, size)
    gaps = np.array([s.gap for s in stops])
    penalties = np.array([s.stiffness for s in stops])

    def evaluate(q):
        force = penalties * np.maximum(normals @ q - gaps, 0.0)
        return force, force @ normals

    return evaluate


def _fu_response(m, k, u, v, load, f0, stops, clock, lengths):
    """Fu–de Vogelaere for position-dependent forces, including initial contact.

    Bootstrap the previous midpoint using a backward half-step Taylor expansion
    and the initial applied force. Simpson integration corrects velocity.
    """
    link = _elastic_links(stops, len(m))
    h = clock[1]
    history = np.empty((len(clock), 3, len(m)))
    normal = np.empty((len(clock), len(stops)))
    normal[0], contact = link(u)
    a = (f0 - k * u - contact) / m
    history[0] = (u, v, a)
    prev = u - h * v / 2 + h * h * a / 8
    previous_mid = (f0 - k * prev - link(prev)[1]) / m
    for i in range(1, len(clock)):
        mid = u + h * v / 2 + h * h * (4 * a - previous_mid) / 24
        am = (load(clock[i - 1] + h / 2) - k * mid - link(mid)[1]) / m
        u = u + h * v + h * h * (a + 2 * am) / 6
        normal[i], contact = link(u)
        end = (load(clock[i]) - k * u - contact) / m
        v = v + h * (a + 4 * am + end) / 6
        history[i] = (u, v, end)
        previous_mid, a = am, end
    if not np.isfinite(history).all() or not np.isfinite(normal).all():
        raise FloatingPointError("Non-finite Fu–de Vogelaere history.")
    return GeneralizedHistory(
        clock,
        history[:, 0],
        history[:, 1],
        history[:, 2],
        normal,
        np.zeros_like(normal),
        np.zeros_like(normal),
        tuple(map(int, np.cumsum(lengths))),
    )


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
    corrector. Only nonlinear Newmark methods accept solver_options.

    'fu_de_vogelaere' explicitly predicts midpoints (loads also sampled at
    half-steps). Check contact time resolution separately. 'newmark_link_release'
    is an opt-in convention for a preload initially equilibrated WITHOUT
    the stops: the first acceleration predictor excludes them. The returned
    initial force reports the closure at release. The velocity impulse uses
    Simpson quadrature with the first midpoint replacing its missing left
    endpoint. Both methods require elastic, frictionless stops.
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
    methods = (
        "central_difference",
        "newmark",
        "fu_de_vogelaere",
        "newmark_link_release",
    )
    if method not in methods:
        raise ValueError("Choose one of: " + ", ".join(methods))
    link_release = method == "newmark_link_release"
    explicit = method == "central_difference"
    if explicit and np.any(dt * np.sqrt(k / m) >= 2):
        raise ValueError("Explicit step reaches the linear stability limit.")
    lengths = tuple(
        _positive_integer(i, name="steps")
        for i in np.atleast_1d(np.asarray(steps, dtype=object))
    )
    if not lengths:
        raise ValueError("Specify at least one block.")
    stops = tuple(stops)
    if any(not isinstance(s, UnilateralStop) or len(s.normal) != size for s in stops):
        raise ValueError("Each stop needs one normal coefficient per coordinate.")
    if solver_options is not None:
        from .solvers import NewtonSolverOptions

        if (
            explicit
            or method == "fu_de_vogelaere"
            or not stops
            or not isinstance(solver_options, NewtonSolverOptions)
        ):
            raise ValueError(
                "Supply NewtonSolverOptions only for the nonlinear Newmark corrector."
            )
        solver_options.require_residual_search()

    def initial(value, name):
        return np.zeros(size) if value is None else _vector(value, name, size)

    def load(t):
        return _vector(force(t) if callable(force) else force, "force", size)

    u0 = initial(initial_position, "initial_position")
    v0 = initial(initial_velocity, "initial_velocity")
    f0 = load(0.0)
    count = sum(lengths)
    clock = np.arange(count + 1) * dt
    if method == "fu_de_vogelaere":
        return _fu_response(m, k, u0, v0, load, f0, stops, clock, lengths)
    if link_release:
        if not stops:
            raise ValueError("The link release procedure needs at least one stop.")
        elastic = _elastic_links(stops, size)
    # DG0 on a unit interval represents the generalized coordinates exactly;
    # no artificial spatial stiffness, quadrature weights or boundary masses.
    cell = mesh.create_unit_interval(MPI.COMM_SELF, 1)
    V = fem.functionspace(cell, ("DG", 0, (size,)))
    q = fem.Function(V, name="GeneralizedPosition")
    q.x.array[:] = u0
    motion = state.second_order_state(q)
    motion.v.value.x.array[:] = motion.v_mid.value.x.array[:] = v0
    a, b = ufl.TrialFunction(V), ufl.TestFunction(V)
    M = operators.from_ufl(
        ufl.dot(ufl.elem_mult(ufl.as_vector(m), a), b) * ufl.dx, name="mass"
    )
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
    residual = operators.from_ufl(
        ufl.dot(internal, b) * ufl.dx, name="balance", role="residual"
    )
    vector = _Residual(assembly.make_form(residual.expression))
    motion.a.value.x.array[:] = -vector.assemble_vector() / m
    if link_release:
        motion.a.value.x.array[:] = (f0 - k * u0) / m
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
                if link_release:
                    f_mid = load(clock[index - 1] + dt / 2)
                F.value = load(clock[index])
                if explicit:
                    step.step(dt, time=clock[index], residual_operator=vector)
                else:
                    step.run(until_step=index)
                if link_release:
                    old_u, old_v, old_a = history[index - 1]
                    mid = 0.5 * (old_u + motion.u.value.x.array)
                    a_mid = (f_mid - k * mid - elastic(mid)[1]) / m
                    left = a_mid if index == 1 else old_a
                    motion.v.value.x.array[:] = (
                        old_v + dt * (left + 4 * a_mid + motion.a.value.x.array) / 6
                    )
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
