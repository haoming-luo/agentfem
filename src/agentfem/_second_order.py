# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Initial data and fixed-operator contract for linear second-order weak forms."""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from . import input_effects
from .provenance import collective_call


def _check_data(state, supports, *, supplied=False):
    u, v = state.u.value, state.v.value
    valid = np.isfinite(u.x.array).all() and np.isfinite(v.x.array).all()
    if supplied:
        valid &= np.isfinite(state.a.value.x.array).all()
    if supports:
        # DirichletBC.set writes the constrained entries. Read only those rows.
        prescribed = np.empty_like(u.x.array)
        for bc in supports:
            bc.set(prescribed)
            indices, _ = bc.dof_indices()
            valid &= (np.abs(u.x.array[indices] - prescribed[indices]) <= 1e-13).all()
            valid &= (np.abs(v.x.array[indices]) <= 1e-13).all()
            if supplied:
                valid &= (np.abs(state.a.value.x.array[indices]) <= 1e-13).all()
    if not valid:
        raise ValueError("Expected finite initial data matching fixed supports with zero support "
                         "velocity and acceleration.")


@dataclass(frozen=True)
class InitialBalance:
    """Initial data for a linear mechanical or general second-order system."""

    mass: object
    stiffness: object
    damping: object
    force: object
    prescribed_motion: bool = False

    def apply(self, step):
        """Solve M a0 = F(0) - C v0 - K u0 on free rows before frame zero."""
        from .problems import _effective_problem

        state = step.state
        comm = state.u.value.function_space.mesh.comm
        if self.prescribed_motion:
            # An explicit state includes its initial acceleration.
            collective_call(lambda: _check_data(state, step._fixed_supports, supplied=True),
                            comm=comm, label="Second-order initial data")
            return

        with load_trial(step, 0.):
            collective_call(lambda: _check_data(state, step._fixed_supports),
                            comm=comm, label="Second-order initial data")
            state.u.value.x.scatter_forward()
            state.v.value.x.scatter_forward()
            terms = [(self.mass.expression, 1., 0., None)]
            if self.damping is not None:
                terms.append((self.damping.expression, 0., 1., state.v.value))
            terms.append((self.stiffness.expression, 0., 1., state.u.value))
            try:
                _effective_problem(
                    terms, self.force, state.a_next.value, step.problem.bcs,
                    step.problem.solver_options,
                ).solve()
                state.a.assign(state.a_next)
            finally:
                state.rollback()


def initialize(system, state, velocity, supports):
    comm = state.u.value.function_space.mesh.comm
    collective_call(lambda: _initialize_local(system, state, velocity, supports),
                    comm=comm, label="Second-order initial data")
    state.u.value.x.scatter_forward()
    state.v.value.x.scatter_forward()


def _initialize_local(system, state, velocity, supports):
    space = state.u.value.function_space
    for operator in (system.M, system.C, system.K, system.F):
        if operator is None:
            continue
        if not hasattr(operator, "expression"):
            raise TypeError("Wrap integrated weak forms with operators.from_ufl(form, name=...).")
        if any(a.ufl_function_space() != space for a in operator.expression.arguments()):
            raise ValueError("All second-order operators must use the current field space.")
        if any(c is state.u.value for c in operator.expression.coefficients()):
            raise ValueError("Use the trial argument, not the evolving solution, in a linear system.")
    if any(not space._cpp_object.contains(bc.function_space) for bc in supports):
        raise ValueError("Fixed supports must belong to the current field space.")
    if hasattr(velocity, "function_space") and velocity.function_space != space:
        raise ValueError("Initial velocity must use the current field space.")
    if velocity is not None:
        state.v.value.interpolate(velocity)
    _check_data(state, supports)


def _values(coefficient):
    return coefficient.x.array if hasattr(coefficient, "x") else coefficient.value


def _coefficients(*operators):
    from ._operator_lifecycle import live_coefficients

    return {id(c): _values(c) for c in live_coefficients(*operators)}


@contextmanager
def _restore_inputs_on_error(arrays, fixed=()):
    snapshots = [(data, data.copy()) for data in arrays]
    try:
        yield
    except BaseException:
        for data, previous in (*fixed, *snapshots):
            data[...] = previous
        raise


@dataclass(frozen=True, kw_only=True)
class _FixedLoad(input_effects.TimeInputUpdate):
    """Keep the actual load at the accepted station until the trial succeeds."""
    fixed: tuple
    loads: tuple
    comm: object

    @contextmanager
    def trial(self, t, check=None):
        def apply():
            self.callback(float(t))
            if check is not None:
                check()

        with _restore_inputs_on_error(self.loads, self.fixed):
            collective_call(apply, comm=self.comm, label="Second-order load")
            yield

    def __call__(self, t):
        # Direct calls have no corrector.
        with self.trial(t):
            pass


@contextmanager
def load_trial(step, t):
    """Keep all ranks on the same side of the next dynamic assembly."""
    update = step.update_load
    if update is None:
        yield
        return

    state, model = step.state, step._initial_balance
    comm = state.u.value.function_space.mesh.comm
    # Predictors already use this accepted configuration. An arbitrary callback
    # must not rewrite it or change fixed supports, even on a failed increment.
    protected = [x.value.x.array for x in (state.u, state.v, state.a)]
    protected.extend(_values(bc.g) for bc in step._fixed_supports)
    frozen = tuple((data, data.copy()) for data in protected)

    def unchanged():
        if any(not np.array_equal(data, old) for data, old in frozen):
            raise ValueError("A load update cannot change accepted motion or fixed supports.")

    if isinstance(update, _FixedLoad):
        with _restore_inputs_on_error((), frozen), update.trial(t, unchanged):
            yield
        return

    arrays = {}
    if model is not None:
        arrays = _coefficients(model.force)
        if getattr(update, "changes_operator", True):
            arrays.update(_coefficients(model.mass, model.damping, model.stiffness))
    # A registered amplitude is updated even when F was provided separately.
    for item in getattr(update, "updates", (update,)):
        if isinstance(item, input_effects._DrivenInput) and item.target is not None:
            arrays[id(item.target)] = _values(item.target)

    def apply():
        update(t)
        unchanged()
        if any(not np.isfinite(data).all() for data in arrays.values()):
            raise ValueError("Expected finite dynamic coefficients.")

    with _restore_inputs_on_error(arrays.values(), frozen):
        collective_call(apply, comm=comm, label="Dynamic time input")
        yield


def fixed_load_update(system, state, supports, callback):
    if callback is None:
        return None
    plan = input_effects.compose(callback)
    rhs = input_effects.normalize_effects("rhs")
    for item in plan.updates:
        if item.declaration == "explicit" and item.effects != rhs:
            raise ValueError("Only right-hand-side updates are supported by this linear time driver.")
    declared = input_effects.as_update(callback)
    identity = declared.identity
    if isinstance(callback, input_effects.TimeInputPlan):
        record = plan.summary()
        identity = record if record["restart_identity_bound"] else None
    operators = _coefficients(system.M, system.C, system.K)
    fixed = tuple((data, data.copy()) for data in operators.values())
    loads = tuple(data for key, data in _coefficients(system.F).items() if key not in operators)

    def local_update(t):
        callback(t)
        if supports:
            _check_data(state, supports)
        if any(not np.array_equal(data, old) for data, old in fixed):
            raise ValueError("update_load may change F(t) only; M, C and K must remain fixed.")
        if any(not np.isfinite(data).all() for data in loads):
            raise ValueError("Expected finite load coefficients.")

    return _FixedLoad(local_update, rhs, name=declared.name, identity=identity, fixed=fixed,
                      loads=loads, comm=state.u.value.function_space.mesh.comm)
