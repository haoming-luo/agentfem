# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Bridge local, stateful element forces to the existing Explicit step."""

from __future__ import annotations

import numpy as np


class IncrementalResidual:
    """Serial, matrix-free internal + boundary - applied force.

    The element supplies internal(previous, trial), commit() and rollback().
    Its writable force buffer is scratch. Boundary terms add to it via
    add_to_vector(vector, trial) without modifying accepted state. Their
    returned samples are published in declaration order on commit only.
    An optional external(time) supplies an applied nodal vector in the same
    DOF order. Register loads here, not a second time on the parent model.

    Bind the live displacement of the step. In-memory trial rejection only:
    this adapter cannot serialize arbitrary element histories for restart.
    """

    def __init__(self, displacement, *, internal, boundaries=(), external=None):
        from ..fields import unwrap

        self._u = unwrap(displacement)
        if self._u.function_space.mesh.comm.size != 1:
            raise ValueError(
                "IncrementalResidual requires a serial displacement field."
            )
        if not all(
            callable(getattr(internal, name, None))
            for name in ("internal", "commit", "rollback")
        ):
            raise TypeError("Internal force requires internal, commit and rollback.")
        self.internal = internal
        self.boundaries = tuple(boundaries)
        if not all(
            callable(getattr(b, "add_to_vector", None)) for b in self.boundaries
        ):
            raise TypeError("Boundary contributions require add_to_vector.")
        if external is not None and not callable(external):
            raise TypeError("external(time) must supply a nodal force vector.")
        self.external = external
        self.boundary_values = ()
        self._previous = self._u.x.array.copy()
        self._time = 0.0
        self._pending = None

    def validate_binding(self, state, model, checkpoint):
        assumption = getattr(self.internal, "required_assumption", None)
        if assumption is not None and model.study.assumption != assumption:
            raise ValueError(f"Element requires a {assumption} study.")
        if self._u is not state.u.value:
            raise ValueError("Bind the internal force to this Step's displacement.")
        if model.loads or model.boundary_models:
            raise ValueError("Explicit residual owns its applied and boundary forces.")
        if checkpoint is not None:
            raise ValueError("IncrementalResidual does not support durable restart.")

    def update_time(self, time):
        # The standard integrator overwrites u with its constrained prediction.
        # Preserve the previous accepted u before it does so.
        self._time = float(time)
        self._previous[:] = self._u.x.array

    def assemble_vector(self):
        if self._pending is not None:
            raise RuntimeError("Commit or roll back the current force trial first.")
        try:
            trial = self._u.x.array
            force = self.internal.internal(self._previous, trial)
            if (
                not isinstance(force, np.ndarray)
                or force.shape != trial.shape
                or np.shares_memory(force, trial)
                or np.shares_memory(force, self._previous)
            ):
                raise ValueError("Element force must be an independent nodal vector.")
            samples = tuple(b.add_to_vector(force, trial) for b in self.boundaries)
            if self.external is not None:
                applied = np.asarray(self.external(self._time))
                if applied.shape != force.shape:
                    raise ValueError("Applied load must match the scalar DOF layout.")
                force -= applied
            if not np.isfinite(force).all():
                raise FloatingPointError("Non-finite explicit residual.")
            self._pending = tuple(
                None if s is None else np.array(s, copy=True) for s in samples
            )
            return force
        except BaseException:
            self.rollback()
            raise

    def commit(self):
        if self._pending is None:
            raise RuntimeError("No assembled trial to commit.")
        self.internal.commit()
        self.boundary_values = self._pending
        self._pending = None

    def rollback(self):
        self._pending = None
        self.internal.rollback()

    def summary(self):
        def describe(item):
            return item.summary() if hasattr(item, "summary") else type(item).__name__

        return dict(
            kind="incremental_residual",
            internal=describe(self.internal),
            boundaries=[describe(b) for b in self.boundaries],
            applied_load=self.external is not None,
            restart=False,
        )

    @staticmethod
    def checkpoint_capabilities():
        from ..checkpointing import CheckpointCapabilities, TRANSIENT_CHECKPOINT_SCHEMA

        return CheckpointCapabilities(
            schemas=(TRANSIENT_CHECKPOINT_SCHEMA,),
            boundary="accepted_step",
            payload_scope="field_state",
            state_components=("element trial state in memory",),
            atomic_publication=False,
            rank_count_portability="unsupported",
            identity_scope=("element and boundary operators",),
            limitations=("No durable restart for incremental element state.",),
        )
