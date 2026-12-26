# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Initial data and fixed-operator contract for linear second-order weak forms."""

import numpy as np

from . import input_effects
from .provenance import collective_call


def _check_data(state, supports):
    u, v = state.u.value, state.v.value
    valid = np.isfinite(u.x.array).all() and np.isfinite(v.x.array).all()
    if supports:
        prescribed = u.x.array.copy()
        for bc in supports:
            bc.set(prescribed)
            indices, _ = bc.dof_indices()
            valid &= np.allclose(u.x.array[indices], prescribed[indices], rtol=0, atol=1e-13)
            valid &= np.allclose(v.x.array[indices], 0., rtol=0, atol=1e-13)
    if not valid:
        raise ValueError("Expected finite initial data matching fixed supports with zero support velocity.")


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


def fixed_load_update(system, state, supports, callback):
    if callback is None:
        return None
    declared = input_effects.as_update(callback)
    if declared.declaration == "explicit" and declared.effects != input_effects.normalize_effects("rhs"):
        raise ValueError("Only right-hand-side updates are supported by this linear time driver.")
    fixed = {}
    for op in (system.M, system.C, system.K):
        if op is not None:
            form = op.expression
            for c in (*form.coefficients(), *form.constants()):
                if id(c) in fixed:
                    continue
                data = c.x.array if hasattr(c, "x") else c.value
                fixed[id(c)] = data, data.copy()

    def local_update(t):
        callback(t)
        if supports:
            _check_data(state, supports)
        if any(not np.array_equal(data, old) for data, old in fixed.values()):
            raise ValueError("update_load may change F(t) only; M, C and K must remain fixed.")

    def update(t):
        # Do not enter assembly on any rank if a peer rejected the load.
        collective_call(lambda: local_update(t), comm=state.u.value.function_space.mesh.comm,
                        label="Second-order load")

    return input_effects.update(update, effects="rhs", name=declared.name, identity=declared.identity)
