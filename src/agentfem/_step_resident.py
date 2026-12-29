# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower registered solid materials into the shared explicit workflow."""

from dataclasses import replace
from functools import wraps
from time import perf_counter

import numpy as np

from . import checkpointing, operators, procedures, state, time
from ._compute_learning import observed
from ._transient_problems import (
    ExplicitDynamicsStep, _transient_checkpoint_capabilities, _validate_transient_output,
    _write_scheduled_checkpoint,
)
from ._transient_history import _validate_transient_history
from .mechanics import _resident_inputs as inputs
from .mechanics._resident_solid import ResidentSolid
from .time._resident_state import Station, fingerprint
from .provenance import content_fingerprint


def _prepare(model, request, *, inspect=False):
    """Inspect and lower the same physical inputs. Inspection advances no state."""
    options = request.options
    policy = options["execution_kernel"]
    _validate_transient_output(options.get("output"))
    _validate_transient_history(request.execution_policy.history)
    checkpointing.preflight_contract(_WindowOperator, options.get("checkpoint"))
    if (model.study.dimension != 3 or model.study.physics != "solid_mechanics"
            or model.eigenstrains):
        raise NotImplementedError("Resident execution requires unaugmented 3D solid mechanics.")
    target = request.target
    from ._model_support import domain
    if (target is None or not hasattr(target, "function_space")
            or target.function_space.mesh is not domain(model.mesh)):
        raise ValueError("Resident displacement must be defined on the model mesh.")
    xyz, cells = inputs.cell_data(target)
    steps, dt = options["steps"], options["dt"]
    for name in ("steps", "history_every", "save_every", "print_every"):
        value = options.get(name)
        if name == "history_every" and name in options and value is None:
            raise ValueError("history_every must be a positive integer.")
        if value is not None and (isinstance(value, bool)
                or not isinstance(value, (int, np.integer)) or value <= 0):
            raise ValueError(f"{name} must be a positive integer.")
    if (not isinstance(dt, (int, float, np.integer, np.floating)) or isinstance(dt, bool)
            or not np.isfinite(dt) or dt <= 0. or not np.isfinite(float(dt) * int(steps))):
        raise ValueError("Specify a finite, positive numeric dt and total duration.")
    assets = options.get("constraints")
    motion = inputs.PrescribedMotion(model.constraints if assets is None else assets, target)
    density, law = inputs.partition(model, cells)
    force = inputs.dead_force(model, target)
    if options.get("contact_pairs") is not None and model.boundary_models:
        raise ValueError("Use either registered contact pairs or contact_pairs, not both.")
    pairs = tuple(options.get("contact_pairs") or model.boundary_models)
    initial = options.get("state")
    velocity = np.zeros_like(xyz)
    if initial is not None:
        from .fields import unwrap
        if (type(initial) is not state.SecondOrderDynamicsState or unwrap(initial.u) is not unwrap(target)
                or any(f.function_space != target.function_space for f in (initial.v, initial.a))
                or np.any(initial.a.x.array)):
            raise ValueError("Use a matching displacement State with only initial velocities set.")
        velocity = initial.v.x.array.reshape(-1, 3)
    contacts = tuple(inputs.contact_inputs(pairs, options.get("contact_motion_limit"), xyz, cells))
    from .mechanics._resident_assembly import SearchWindows
    search = SearchWindows(xyz, contacts) if policy.adaptive_search else None
    # Adaptive search anchors follow absolute multiples of the window.
    # Fixed contact plans retain their window-independent restart identity.
    search_clock = policy.window if search is not None else False
    args = dict(density=density, law=law, force=force, constrained=motion.indices,
                state_budget_bytes=policy.state_budget_bytes,
                initial_motion=motion.at(0., dt), motion_groups=motion.mapping if motion.moving else None,
                interactions=contacts,
                input_identity=fingerprint(motion.identity, search_clock,
                                           *(content_fingerprint(p.summary()) for p in pairs)))
    from .time._resident_policy import timing_session, workload_identity
    cuda_index = None
    if policy.device == "cuda":
        from .dependencies import cuda_torch
        cuda_index = cuda_torch("explicit dynamics").cuda.current_device()
    body = ResidentSolid(xyz, cells, velocity,
                         device="cpu" if inspect else policy.device, **args)
    if dt >= body.dt_limit:
        raise ValueError(f"dt must be below the resident time increment limit {body.dt_limit:g}.")
    regions = tuple(ids for _, ids in law) if isinstance(law, tuple) else ()
    op = _WindowOperator(body, policy, motion, force, len(cells), regions,
                           inputs.mesh_identity(target.function_space), float(dt), search)
    op.workload = workload_identity(body.storage.identity, options, history=request.execution_policy.history)
    op.increments = int(steps)
    op.timing_session = timing_session()
    op.cuda_index = cuda_index
    if not inspect:
        op.initialize()
    return op


def inspect_execution(model, request):
    return _prepare(model, request, inspect=True).description()


class _WindowOperator:
    """Accepted residual, material history and projections at observation stations."""

    def __init__(self, body, policy, motion, force, cells, regions, mesh_id, dt, search):
        self.regions, self.mesh_id, self.dt = regions, mesh_id, dt
        self.body, self.policy, self.motion, self.force = body, policy, motion, force
        self.cells = cells
        self.search = search

    def initialize(self):
        from uuid import uuid4
        self.trial_id = uuid4().hex
        initial = self.body.storage.accepted_fields() | {"residual": -self.force}
        if self.search is not None:
            initial["search_origin"] = self.search.origin
        self._publish(initial)

    @property
    def latest(self):
        """Resolve an interrupted quiet window before exposing its complete station."""
        return self.station.complete(self.body.storage)

    def _publish(self, fields, pending=None):
        balance = fields["residual"] + self.body.elements.mass[:, None] * fields["a"]
        constrained = self.motion.indices
        reaction = np.zeros_like(balance)
        reaction.ravel()[constrained] = balance.ravel()[constrained]
        fields["reaction"] = reaction
        self.station = Station(fields, pending)

    def description(self):
        return dict(requested=self.policy.summary(), device=self.policy.device,
                    timing_session=self.timing_session, cuda_index=self.cuda_index,
                    workload=self.workload, increments=self.increments,
                    elements=self.cells, points=self.body.elements.npoints,
                    material_fields=list(self.body.material.state_names),
                    state_bytes=2*self.body.storage.stats["state_bank_bytes"],
                    dt_limit=float(self.body.dt_limit), constrained_dofs=len(self.motion.indices),
                    kinematics=self.body.material.kinematics,
                    contact_queries=len(self.body.contact.query),
                    contact_search=dict(self.body.contact.search_stats),
                    friction=self.body.contact.has_friction)

    def summary(self):
        return dict(**self.description(), executed_device=self.body.storage.device, trial_id=self.trial_id,
                    completed=self.body.completed, measurements=dict(self.body.storage.stats))

    def validate_restored_station(self, step):
        # Called inside the shared checkpoint transaction, before any changes
        # to time-dependent inputs or output registration become observable.
        step._check_state()

    @staticmethod
    def checkpoint_capabilities():
        base = _transient_checkpoint_capabilities("accepted material history and residual")
        return replace(base, rank_count_portability="unsupported",
                       limitations=("Same serial mesh and local ordering required.",),
                       evidence=("serial resident window restart",))

    def snapshot(self):
        snapshot = self.body.snapshot()
        output = {k: v.copy() for k, v in self.latest.items()
                  if k not in snapshot["fields"] and k != "reaction"}
        snapshot["output"] = output
        snapshot["output_hash"] = fingerprint(snapshot["checksum"], *(
            fingerprint(k, output[k]) for k in sorted(output)))
        return snapshot

    def restore(self, snapshot):
        output = snapshot["output"]
        if snapshot["output_hash"] != fingerprint(snapshot["checksum"], *(
                fingerprint(k, output[k]) for k in sorted(output))):
            raise ValueError("Invalid resident observation checksum.")
        self.body.restore(snapshot)
        self._publish({k: v.copy() for k, v in (snapshot["fields"] | output).items()})

    def advance(self, stop, dt, *, observe=True):
        start = self.body.completed
        motion = self.motion.window(start, stop, dt)
        extra = {}
        if self.search is not None:
            extra["search_origin"] = self.search.prepare(
                self.body, self.station.fields, dt, refresh=start % self.policy.window == 0)
        pending = None if observe else {}
        fields = self.body.advance(dt, stop-start, capture=self.policy.capture, motion=motion,
                                   deferred=pending)
        self._publish(fields | extra, pending)


def _copy_fields(history, latest):
    for key in ("u", "v", "a"):
        getattr(history, key).x.array[:] = latest[key].ravel()
    # At a station scratch state denotes the accepted endpoint. This is the
    # same convention as a rollback on the ordinary central-difference path.
    history.rollback()


class _ResidentStep(ExplicitDynamicsStep):
    """Only the execution cadence changes. Use ordinary result and restart I/O."""

    def save_checkpoint(self, path, *, portable=False):
        if portable:
            raise NotImplementedError("Resident restart requires the same serial partition.")
        self._check_state()
        return super().save_checkpoint(path, portable=False)

    @wraps(ExplicitDynamicsStep.run)
    def run(self, **kwargs):
        self._check_state()
        domain = kwargs.get("domain")
        if domain is not None and domain is not self.state.u.function_space.mesh:
            raise ValueError("Use the bound resident mesh for output.")
        return super().run(**kwargs)

    def load_checkpoint(self, path):
        self.residual.body.storage.require_idle()
        super().load_checkpoint(path)
        self.state.rollback()
        self.integrator.last_residual_owned = self.residual.latest["residual"].ravel()

    def _check_state(self, *, full=True):
        operator = self.residual
        if full:
            operator.body.storage.require_idle()
        completed = self.completed_steps
        if (self.dt != operator.dt or completed != operator.body.completed
                or (completed and operator.body.storage.dt != self.dt)
                or len(self.accepted_times) != completed
                or (completed and self.accepted_times[-1] != completed*self.dt)
                or (full and any(t != i*self.dt for i, t in enumerate(self.accepted_times, 1)))):
            raise ValueError("Time grid disagrees with the accepted resident window.")
        if inputs.mesh_identity(self.state.u.function_space) != operator.mesh_id:
            raise ValueError("Bound resident mesh changed. Rebuild the Step.")
        if any(
                not np.array_equal(getattr(self.state, k).x.array, operator.latest[k].ravel())
                for k in ("u", "v", "a")):
            raise ValueError("Nodal fields disagree with the accepted resident window.")

    def _run_increments(self, stepper, accept, progress, write=None):
        from .time._resident_policy import runtime_workload, timing_session
        op = self.residual
        if op.timing_session != timing_session():
            op.timing_session = None
        op.workload = runtime_workload(self, progress)
        observe = bool(self.history_requests or self.history_monitor is not None
                       or callable(progress) or hasattr(progress, "emit"))
        limit = 1 if observe else op.policy.window
        batch = []
        for info in stepper:
            batch.append(info)
            # An off-grid checkpoint may split a search window, but must
            # not shift later candidate rebuilds or change their stability bound.
            inside = info.index % limit != 0 if op.search is not None else len(batch) < limit
            check = observe or (write is not None and info.should_save)
            publish = (check or info.index == stepper.stop_step or (progress and info.should_print)
                       or (self.checkpoint_policy and self.checkpoint_policy.due(info.index, self.steps)))
            if inside and not publish:
                continue
            self._advance_window(batch, accept, check=check, publish=publish)
            # A durable checkpoint may already have replaced its predecessor.
            # Never rewind an accepted station after irreversible file I/O.
            _write_scheduled_checkpoint(self)
            if write is not None:
                write(info)
            batch.clear()

    def _advance_window(self, batch, accept, *, check, publish):
        op = self.residual
        last = batch[-1]
        station = self.completed_steps
        previous = op.station
        prior_residual = self.integrator.last_residual_owned
        logs = (self.accepted_times, self.history_records, self.execution_events)
        lengths = tuple(map(len, logs))
        started = perf_counter()
        try:
            with op.body.storage.transaction():
                op.advance(last.index, self.dt, observe=publish)
                _copy_fields(self.state, op.station.fields)
                self.integrator.last_residual_owned = op.station.fields["residual"].ravel()
                self._update_inputs(last.time)
                # Keep every accepted time and event. Stateful observations,
                # per-step callbacks and checkpoint requests split the batch.
                for info in batch:
                    accept(info, checkpoint=False)
                if check:
                    self._check_state(full=False)
        except BaseException:
            self.completed_steps = station
            op.station = previous
            _copy_fields(self.state, previous.fields)
            self.integrator.last_residual_owned = prior_residual
            for records, n in zip(logs, lengths, strict=True):
                del records[n:]
            self.dt = op.dt
            self._update_inputs(station*self.dt)
            raise
        self.performance.add("resident_window", perf_counter()-started)

    def _update_inputs(self, t):
        for item in self.prescribed:
            if hasattr(item, "update"):
                item.update(t)

    @observed
    def solve_result(self, **options):
        self._check_state()
        result = super().solve_result(**options)
        self._check_state()
        op = self.residual
        result.metadata["resident_execution"] = op.summary()
        for i, points in enumerate(op.regions):
            result.add_field(f"STATE_R{i}_POINT_IDS", points.copy(), location="quadrature",
                             description="Zero-based flat indices into S in cell-major, Basix quadrature order.")
        inputs.publish_observations(result, op.latest, op.cells)
        for key in op.body.material.state_names:
            order = (f"STATE_{key.split('_', 1)[0]}_POINT_IDS" if op.regions else
                     "the flattened cell-major order of S")
            result.add_field("STATE_" + key.upper(), op.latest[key].copy(), location="quadrature",
                             description=f"Accepted history in the order given by {order}.")
        result.add_field("RF", op.latest["reaction"].copy(), location="nodal",
                         description="Constrained reaction including nodal inertia.")
        return result


def lower(model, request):
    opts = request.options
    target = request.target
    # Partial structural validation, followed by exactly one numerical bind.
    model.check(target=target, step_options=dict(execution_kernel=opts["execution_kernel"],
                                               method="central_difference"))
    op = _prepare(model, request)
    mass = np.repeat(op.body.elements.mass, 3)
    inertia = operators.LumpedMassOperator(mass, 1./mass, function_space=target.function_space)
    fields = opts.get("state") or state.second_order_state(target)
    step = _ResidentStep(
        name=opts.get("name") or "explicit_dynamics", state=fields, study=model.study,
        integrator=time.explicit.central_difference(state=fields, mass=inertia),
        residual=op, dt=float(opts["dt"]), steps=int(opts["steps"]),
        procedure=procedures.central_difference(), prescribed=op.motion.assets,
        constraints=op.motion.assets, checkpoint_policy=opts.get("checkpoint"),
        stability=dict(method=("lumped_stiffness_and_sliding_bound" if op.body.contact.has_friction
                               else "lumped_elastic_and_penalty_bound"), dt_limit=float(op.body.dt_limit)),
        **{k: opts[k] for k in ("save_every", "history_every", "print_every", "progress",
                                "status_file") if k in opts},
    )
    _copy_fields(fields, op.latest)
    step.integrator.last_residual_owned = op.latest["residual"].ravel()
    return model.add_step(step)
