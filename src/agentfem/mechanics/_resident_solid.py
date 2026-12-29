# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Total-Lagrangian and small-strain central difference with device-resident operator composition.

One owner per accepted window. No host decisions between observations. The
procedure supplies dead loads and optional sampled Dirichlet kinematics.
"""

import numpy as np

from ._resident_assembly import Assembly
from ..constitutive._resident_material import bind_material
from ..elements._resident_elements import bind_elements
from ..time import _explicit_arrays as central
from ..time._resident_state import WindowStorage, fingerprint


def _finite(field, shape, label):
    array = np.asarray(field)
    if array.dtype.kind not in "fiu" or array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {label}, expected a real finite array of shape {shape}.")
    return np.array(array, dtype=float, order="C", copy=True)


class ResidentSolid:
    """Advance compatible FP64 operators in bounded, rollback-safe windows."""

    def __init__(self, xyz, cells, velocity, *, density, law, query=None, faces=None,
                 penalty=None, motion=None, interactions=(), device="cpu",
                 force=None, constrained=(), initial_motion=None, motion_groups=None,
                 input_identity="", state_budget_bytes=None):
        self.storage = storage = WindowStorage(device)
        self.xp = xp = storage.xp
        upload = storage.upload
        if np.iscomplexobj(xyz):
            raise ValueError("Expected real mesh.")
        xyz, cells = np.asarray(xyz, float), np.asarray(cells)
        self.elements = elements = bind_elements(xyz, cells, density, xp, upload)
        self.material = bind_material(law, xp, upload, elements.npoints)
        mass = elements.mass
        self.kinematics = elements.kinematics(self.material.kinematics, xyz, upload)
        self.xyz = upload(xyz)
        self.inverse_mass = upload(1. / mass[:, None])
        if any(x is not None for x in (query, faces, penalty, motion)):
            if interactions or any(x is None for x in (query, faces, penalty, motion)):
                raise ValueError("Supply either interactions or a complete single triangle contact.")
            interactions = (dict(query=query, faces=faces, penalty=penalty, motion=motion),)
        self._assembly = Assembly(storage, elements, self.material.modulus_bound, xyz, interactions)
        sliding = self.contact.has_friction
        work_bytes = len(self.contact.query) * 8 if sliding else 0
        size = 2 * (3*xyz.nbytes + self.material.history_bytes + work_bytes)
        if state_budget_bytes is not None and size > state_budget_bytes:
            raise MemoryError(f"Resident state needs {size} bytes, budget {state_budget_bytes}.")
        _, _, gaps, _, ok = self.contact.evaluate(self.xyz)
        if not bool(ok & (gaps >= 0.).all()):
            raise ValueError("Initial contact requires resolved, non-penetrating projections within bounds.")

        velocity = _finite(velocity, xyz.shape, "initial velocity")
        force = np.zeros_like(xyz) if force is None else _finite(force, xyz.shape, "force")
        self.force = upload(force) if np.any(force) else None
        acceleration = force / mass[:, None]
        indices = np.asarray(constrained)
        if (indices.ndim != 1 or (indices.size and (indices.dtype.kind not in "iu"
                or indices.min() < 0 or indices.max() >= xyz.size
                or np.unique(indices).size != len(indices)))):
            raise ValueError("Expected distinct constrained scalar DOFs.")
        indices = indices.astype(np.int64)
        self.indices = upload(indices)
        self._motion_width = len(indices)
        self._motion_groups = None
        if motion_groups is not None:
            groups = np.asarray(motion_groups)
            if groups.shape != indices.shape or groups.dtype.kind not in "iu" or not groups.size:
                raise ValueError("Expected one integer motion group per constrained DOF.")
            self._motion_width = len(np.unique(groups))
            if groups.min() != 0 or groups.max() != self._motion_width - 1:
                raise ValueError("Motion groups must be consecutive and start at zero.")
            self._motion_groups = upload(groups.astype(np.int64, copy=False))
        # Tensor indexed assignment of a Python scalar stages a host copy.
        # The prescribed zero must already live on the capture device.
        self._fixed = xp.zeros_like(self.indices, dtype=xp.float64)
        values = (np.zeros((len(indices), 3)) if initial_motion is None else
                  _finite(initial_motion, (len(indices), 3), "initial motion"))
        if np.any(values[:, 0]):
            raise ValueError("Initial displacement must be zero for an unstressed reference.")
        velocity.ravel()[indices] = values[:, 1]
        acceleration.ravel()[indices] = values[:, 2]
        if not np.isfinite(acceleration).all():
            raise ValueError("Invalid initial acceleration.")
        identity = fingerprint("solid.v1", xyz, cells.astype(np.int64), mass, force,
                               indices, velocity, acceleration, input_identity,
                               self.material.identity, self.contact.identity)
        initial = (xp.zeros_like(self.xyz), upload(velocity), upload(acceleration),
                   *self.material.initial_state())
        names = ("u", "v", "a", *self.material.state_names)
        self._end = len(names)
        if sliding:
            names += ("friction_work",)
            initial += (xp.zeros_like(gaps),)
        storage.bind(identity, names, initial)
        self._graphs = None
        self.initial_limit = self.dt_limit
        self._trial, self._mid = xp.empty_like(self.xyz), xp.empty_like(self.xyz)

    @property
    def contact(self):
        return self._assembly.contact

    @property
    def dt_limit(self):
        return self._assembly.dt_limit

    def replace_assembly(self, candidate):
        if self._graphs is not None:
            self._graphs.clear()
        self._assembly = candidate
        stats = self.storage.stats
        stats["contact_rebuilds"] = stats.get("contact_rebuilds", 0) + 1

    @property
    def completed(self):
        return self.storage.completed

    def snapshot(self):
        return self.storage.snapshot()

    def restore(self, snapshot):
        self.storage.restore(snapshot, self.initial_limit)

    def _residual(self, u, contact, history, dt):
        strain, valid = self.kinematics(u)
        stress, updated, material_ok = self.material.update(strain, history, dt)
        if contact is not None:
            result = contact(self.xyz + u)
        else:
            # Preserve the zero-contribution layout without touching all nodes.
            result = self.contact.evaluate(self.xyz)
        secondary, primary, gaps, energy, admissible = result[:5]
        residual = self._assembly.assemble(self.elements.force(stress), secondary, primary)
        if self.force is not None:
            residual -= self.force
        valid = valid & material_ok & admissible & self.xp.isfinite(energy).all()
        return residual, updated, valid, (stress, gaps, energy, secondary, residual, strain, *result[5:])

    def advance(self, dt, steps, *, record_contact=False, capture=False, motion=None, deferred=None):
        """Sampled motion columns are displacement, whole-step velocity, acceleration."""
        if deferred is not None and (type(deferred) is not dict or deferred or record_contact):
            raise ValueError("Deferred fields require an empty private buffer and no contact trace.")
        if (type(steps) is not int or steps < 1 or isinstance(dt, bool)
                or not isinstance(dt, (int, float, np.integer, np.floating))
                or not np.isfinite(dt) or dt <= 0.):
            raise ValueError("Expected positive step count and time increment.")
        dt = float(dt)
        if dt >= self.dt_limit:
            raise ValueError("Time increment exceeds the conservative elastic/contact limit.")
        if self.completed and dt != self.storage.dt:
            raise ValueError("A resident history requires the original time increment.")
        if capture and self.storage.device != "cuda":
            raise ValueError("Graph capture requires CUDA.")
        stats = self.storage.stats
        prior_replays = stats.get("graph_replays", 0)
        try:
            state, result = self._window(dt, steps, record_contact, capture, motion, deferred)
            if deferred is not None:
                # The spare becomes the protected bank on commit. Release
                # any redundant trial history as soon as it has been copied.
                deferred.update(zip(self.storage.names[3:], self.storage.spare[3:], strict=True))
            self.storage.commit(state, self.completed + steps, dt)
        except BaseException:
            if self._graphs is not None:
                self._graphs.clear()
            self.storage.stats["rejected_windows"] += 1
            raise
        stats["committed_windows"] += 1
        stats["graph_windows"] += int(stats.get("graph_replays", 0) > prior_replays)
        return result

    def _window(self, dt, steps, record_contact, capture, motion, deferred):
        xp, store = self.xp, self.storage
        state = store.begin()
        # The device cursor is part of the replayed state. Tensor-valued
        # scalar indexing would synchronize on CUDA, so use index_select.
        if motion is not None:
            prescribed, cursor = store.stage_motion(_finite(motion, (steps, self._motion_width, 3), "motion"))
        state += (xp.isfinite(state[0]).all(),)
        trial, mid = self._trial, self._mid
        contact = (self.contact.window(self.xyz + state[0], dt, capture=capture)
                   if self.contact.pairs else None)
        if record_contact:
            shape = (steps, len(self.contact.query), 4)
            trace = np.empty(shape) if xp is np else self.xyz.new_empty(shape)

        def observe(i, result):
            if record_contact:
                trace[i, :, 0] = result[1]
                trace[i, :, 1:] = -result[3]

        def increment(current, row=None):
            u, v, a = current[:3]
            central.predict_into(xp, trial, u, v, a, dt, scratch=mid)
            central.half_step_into(xp, mid, v, a, dt)
            if motion is not None:
                if row is None:
                    point = xp.index_select(prescribed, 0, cursor)[0]
                    cursor.add_(1)
                else:
                    point = prescribed[row]
                if self._motion_groups is not None:
                    point = point[self._motion_groups]
            if len(self.indices):
                trial.reshape(-1)[self.indices] = self._fixed if motion is None else point[:, 0]
            r, history, valid, outputs = self._residual(trial, contact, current[3:self._end], dt)
            if self.contact.has_friction:
                work = current[self._end] + outputs[-1]
                valid = valid & xp.isfinite(work).all() & (work >= current[self._end]).all()
                history += (work,)
            central.acceleration_into(xp, a, r, self.inverse_mass)
            central.half_step_into(xp, v, mid, a, dt)
            if len(self.indices):
                a.reshape(-1)[self.indices] = self._fixed if motion is None else point[:, 2]
                v.reshape(-1)[self.indices] = self._fixed if motion is None else point[:, 1]
            ok = current[-1] & valid & xp.isfinite(v).all() & xp.isfinite(r).all()
            return (trial, v, a, *history, ok), outputs

        if capture:
            from ..time._cuda_step import WindowGraphs
            if self._graphs is None:
                self._graphs = WindowGraphs(store.stats)
            buffers = (prescribed, cursor) if motion is not None else ()
            outputs = self._graphs.run(xp, state, increment, steps, observe, dt=dt, motion=buffers)
        else:
            for i in range(steps):
                updated, outputs = increment(state, i)
                observe(i, outputs)
                trial, state = state[0], updated
        store.stats["acceptance_checks"] += 1
        if not bool(state[-1]):
            raise ValueError("Rejected window: invalid gradient, contact, motion bound or state.")
        stress, gaps, energy, secondary, residual, strain = outputs[:6]
        arrays = dict(zip(store.names, state[:-1], strict=True))
        arrays.update(stress=stress, gaps=gaps, residual=residual,
                      contact_energy=energy, contact_force=-secondary)
        if self.material.kinematics == "finite_strain":
            # Compute observation-only fields outside the increment. Publish
            # Cauchy stress in S for either kinematics, plus the original PK1.
            from ..elements._resident_elements import _determinant
            jac = _determinant(xp, strain)
            arrays.update(deformation_gradient=strain, first_piola=stress,
                          stress=(stress @ strain.swapaxes(1, 2)) / jac[:, None, None],
                          stored_energy=self.material.energy(strain, state[3:self._end]))
        if self.contact.has_friction:
            arrays.update(tangential_force=outputs[6], slip_increment=outputs[7],
                          friction_increment=outputs[8])
        if record_contact:
            arrays["trace"] = trace
        result = store.read_fields(arrays, immediate=("u", "v", "a", "residual"), deferred=deferred)
        if record_contact:
            trace_host = result.pop("trace")
            result.update(gap_history=trace_host[:, :, 0], force_history=trace_host[:, :, 1:])
        return state[:-1], result
