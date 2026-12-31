# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Integrate 3-D rigid tools at material points of a finite-rotation shell."""

from hashlib import sha256
import json

import numpy as np
import ufl

from .. import loads
from ..boundary_models.shell_surface import AmbiguousProjection, ToolProjector
from ..boundary_models.contact_work import _translation_work
from ..boundary_models._surface_response import _built_in_laws, face_response
from ..constitutive.quadrature import QuadratureField, _QuadratureExpressionEvaluator


def force_bracket(probe, start, bounds, target):
    """Find a local sign change before Brent iteration on a monotone branch.

    The previous tangent may be very small near lift-off. Limit the distance
    between consecutive displacement probes instead of extrapolating through
    a second contact. No probe commits a new physical time.
    """
    lo, hi = bounds
    initial = probe(start)
    span = (hi - lo) / 10.0
    endpoints = {}
    limits = (hi, lo) if initial < 0 else (lo, hi)
    for limit in limits:
        pos, residual = start, initial
        count = max(1, int(np.ceil(abs(limit - start) / span)))
        for trial in np.linspace(start, limit, count + 1)[1:]:
            if trial == pos:
                continue
            value = probe(float(trial))
            if np.signbit(value) != np.signbit(residual):
                return min(pos, trial), max(pos, trial)
            pos, residual = trial, value
        endpoints[limit] = target + residual
    raise ValueError(
        f"Cannot bracket {target:g} along the tool axis within travel_bounds {bounds}. "
        f"Endpoint forces are {endpoints[lo]:g} and {endpoints[hi]:g}. "
        "Check tool direction, contact gap and force target."
    )


def _field(domain, name, shape, degree):
    return QuadratureField.create(domain, name=name, degree=degree, value_shape=shape)


class _FaceForms:
    """Same virtual work for all tools; offset and axis are runtime data."""

    def __init__(self, shell, test, offset, thickness_mode, ctrl=None, *, degree=4, explicit=False):
        from dolfinx import fem
        domain = shell.section.domain
        self.face = face = shell.face_position(signed_offset=fem.Constant(domain, float(offset)),
                                               thickness_mode=thickness_mode)
        self.force = _field(domain, "face_traction", (3,), degree)
        self.measure = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": degree})
        # Both paths differentiate the offset face for the physical moment.
        # Only an implicit Newton correction needs the traction derivative.
        traction = self.force.function
        if not explicit:
            self.anchor = _field(domain, "face_trial", (3,), degree)
            self.jac = _field(domain, "face_tangent", (3, 3), degree)
            traction += self.jac.function * (face - self.anchor.function)
        self.travel = None
        if ctrl is not None:
            self.travel = fem.Constant(domain, float(ctrl.initial_travel))
            self.travel_anchor = fem.Constant(domain, float(ctrl.initial_travel))
            axis = fem.Constant(domain, np.asarray(ctrl.direction, dtype=np.float64))
            # Linearize at the same physical surface point and tool pose.
            # Coulomb sliding need not give transposed off-diagonal blocks.
            traction -= self.jac.function * axis * (self.travel - self.travel_anchor)
            self.reaction = ufl.dot(axis, traction) * self.measure
        self.work = ufl.dot(traction, ufl.derivative(face, shell.state, test)) * self.measure


def _face_identity(inputs, cells, indices, geometry, rule):
    """Bind reference inputs and point order, independent of Jacobian evaluation."""
    digest = inputs.copy()
    digest.update(b"agentfem.shell.reference-face.v2")
    # Use fixed-width indices across ABIs. Only the dimensionless Basix
    # reference table is canonicalized. Mesh coordinates stay bit-exact.
    for a, dtype in ((cells, "<i8"), (indices, "<i8"), (geometry[0], "<f8"),
                     (geometry[1], "<i8"), (rule.points.round(13), "<f8"),
                     (rule.weights.round(13), "<f8")):
        digest.update(str(a.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return digest.hexdigest()


class _Face(_FaceForms):
    def __init__(self, shell, pair, test, *, coupled=False, explicit=False):
        self.pair = pair
        self.projector = ToolProjector(pair, motion_window=explicit)
        self.domain = domain = shell.section.domain
        self.offset = shell.section.thickness * (0.5 if pair.side == "top" else -0.5)
        super().__init__(shell, test, self.offset, pair.thickness_mode,
                         pair.force_control if coupled else None, degree=pair.quadrature_degree,
                         explicit=explicit)
        self.evaluate = _QuadratureExpressionEvaluator.create(self.face, self.force, value_shape=(3,))
        points = len(self.force.points)
        cells = np.arange(self.force.point_count // points)
        if pair.region is not None:
            from ..mesh import CellRegion

            if not isinstance(pair.region, CellRegion) or pair.region.domain is not domain:
                raise ValueError(f"{pair.name}: select a cell region on the shell mesh.")
            cells = np.unique(pair.region.cell_tags.find(pair.region.tag))
            if not len(cells):
                raise ValueError(f"{pair.name}: empty shell region.")
        self.index = (cells[:, None] * points + np.arange(points)).ravel()
        self.weights = self.force.owned_physical_weights()[self.index]
        self.cells = domain.topology.original_cell_index[self.index // points]
        self.q = self.index % points
        from ..constitutive.quadrature import _material_record

        inputs = sha256(
            json.dumps(
                [pair.summary(), self.offset, shell.z.tolist(), _material_record(shell.section.material)],
                sort_keys=True,
                allow_nan=False,
            ).encode()
        )
        # The physical weights contain a computed Jacobian. Its final bits
        # depend on the compiler even when the input geometry is identical.
        # Retain the old digest only for exact legacy restarts.
        geometry = domain.geometry.x, domain.geometry.dofmaps[0]
        legacy = inputs.copy()
        for a in (self.cells, self.q, self.weights, *geometry):
            legacy.update(np.ascontiguousarray(a).tobytes())
        self.legacy_identity = legacy.hexdigest()
        self.identity = _face_identity(inputs, self.cells, self.q, geometry, self.force)

    def assign(self, field, values):
        if len(self.index) == field.point_count:
            field.assign(values)
        else:
            complete = np.zeros((field.point_count, *field.value_shape))
            complete[self.index] = values
            field.assign(complete)

    def _pose(self, time, travel):
        x = self.evaluate.evaluate()
        if not np.isfinite(x).all():
            raise ValueError(f"{self.pair.name}: degenerate or nonfinite trial shell face.")
        position = self.pair.position(time, travel=travel)
        # The full-domain rule is already in cell/point order. The response
        # owns a snapshot, so do not gather a second copy of the same rows.
        samples = x if self.pair.region is None else x[self.index]
        return x, samples, position

    def trial(self, time, old, *, initial=False, travel=None, tangent=True):
        x, samples, position = self._pose(time, travel)
        response = face_response(self.projector, samples, position, old, tangent=tangent)
        return self._finish(x, position, old, response, initial=initial, travel=travel)

    def _finish(self, x, position, old, response, *, initial=False, travel=None):
        state, K = response
        tangent = K is not None
        if not initial:
            if self.travel is not None:
                self.travel_anchor.value = float(travel)
            self.assign(self.force, state["traction"])
            if tangent:
                self.assign(self.jac, K)
                self.anchor.assign(x)
        force = self.weights @ state["traction"]
        work = (
            0.0
            if initial
            else float(old["work"] + _translation_work(old["force"], force, old["position"], position))
        )
        state.update(force=force, work=np.asarray(work), position=position)
        if (not np.isfinite(force).all() or not np.isfinite(work)
                or (tangent and not np.isfinite(K).all())):
            raise ValueError(f"{self.pair.name}: nonfinite trial contact.")
        return state

    def review(self, state):
        selected = np.flatnonzero(~state["outside"])
        gaps = state["gap"][selected]
        i = selected[np.argmin(gaps)] if selected.size else None
        return dict(
            name=self.pair.name,
            side=self.pair.side,
            offset=self.offset,
            thickness_mode=self.pair.thickness_mode,
            quadrature_degree=self.pair.quadrature_degree,
            points=len(self.index),
            outside=int(state["outside"].sum()),
            minimum_gap=None if i is None else float(state["gap"][i]),
            minimum_at=None if i is None else state["x"][i].tolist(),
            penetrating=int((gaps < 0).sum()),
            area="reference_midsurface",
            initial_penetration_limit=self.pair.initial_penetration_limit,
            translation=state["position"].tolist(),
            force_control=self.pair.force_control.summary() if self.pair.force_control else None,
        )

    def check(self, state):
        detail = self.review(state)
        gap = detail["minimum_gap"]
        if gap is not None and gap < -self.pair.initial_penetration_limit - 1.0e-12:
            raise ValueError(
                f"{self.pair.name}: initial interference {detail}; check tool normals, units and gap."
            )


class SpatialShellEquilibrium:
    """One transaction for all pairs. No accepted state changes during line search."""

    spatial = True
    time_controls = ()

    def __init__(self, shell, pairs, test, incrementation, *, explicit=False):
        if shell.section.domain.comm.size != 1 or shell._reference_position is not None:
            raise ValueError("Spatial shell tools require one rank and a flat initial sheet.")
        from ..steps import AutomaticIncrementation

        self.adaptive = isinstance(incrementation, AutomaticIncrementation)

        if len({pair.thickness_mode for pair in pairs}) > 1:
            raise ValueError("Use one thickness_mode for all tools on a shell.")
        from ..boundary_models.shell_surface import _quadrature_rejection
        reason = _quadrature_rejection(shell.section.domain, pairs)
        if reason:
            raise ValueError(reason)
        controlled = [pair for pair in pairs if pair.force_control is not None]
        if len(controlled) > 1:
            raise ValueError("Spatial contact supports one force-controlled tool and any number of prescribed tools.")
        self.controlled = controlled[0] if controlled else None
        self._travel_rate = None
        self.shell = shell
        self.contacts = {b.name: _Face(shell, b, test, coupled=self.adaptive and b is self.controlled,
                                       explicit=explicit) for b in pairs}
        self.work = sum(f.work for f in self.contacts.values())
        if self.controlled is not None and self.adaptive:
            face = self.contacts[self.controlled.name]
            self.travel, self.reaction = face.travel, face.reaction
        elif self.controlled is not None:
            from dolfinx import fem

            face = self.contacts[self.controlled.name]
            ctrl = self.controlled.force_control
            self.travel = fem.Constant(face.domain, float(ctrl.initial_travel))
            from ..backends._compiled_forms import compile_integral
            axis = fem.Constant(face.domain, np.asarray(ctrl.direction, dtype=np.float64))
            self.reaction = compile_integral(ufl.dot(axis, face.force.function) * face.measure,
                                             shell.state.function_space)
        self._revision = None
        if shell._spatial_states:
            self._previous()
            if set(shell._spatial_states) == set(self.contacts):
                self._revision = shell._revision

    @property
    def tool_travel(self):
        if self.controlled is None:
            return None
        if not self.shell._spatial_states and self.shell.accepted_increment == 0:
            return 0.0
        _, row = self._accepted(self.controlled.name)
        return float(row["position"] @ self.controlled.force_control.direction)

    def _previous(self):
        shell = self.shell
        if shell._spatial_states and set(shell._spatial_states) != set(self.contacts):
            raise ValueError(
                "Changed spatial tool names. Release the previous stage before changing tools."
            )
        previous = {}
        for name, face in self.contacts.items():
            saved = shell._spatial_states.get(name)
            if saved is None:
                # A predictor may already have been applied by the load path.
                field = shell.state.x.array
                temp = field.copy()
                try:
                    field[:] = shell._accepted_state.x.array
                    row = face.trial(shell.accepted_time, None, initial=True, travel=0.0)
                finally:
                    field[:] = temp
                face.check(row)
            else:
                identity, row = saved
                if identity not in (face.identity, face.legacy_identity) or len(row["x"]) != len(face.index):
                    raise ValueError(f"{name}: changed shell surface, mesh, law or motion on restart.")
                ctrl = face.pair.force_control
                travel = None
                if ctrl is not None:
                    travel = float(row["position"] @ ctrl.direction)
                    lo, hi = ctrl.travel_bounds
                    if not (lo - 1e-12 <= travel <= hi + 1.0e-12):
                        raise ValueError(f"{name}: checkpoint travel outside the force-control bounds.")
                    self.travel.value = travel
                if not np.allclose(
                    row["position"],
                    face.pair.position(shell.accepted_time, travel=travel),
                    atol=1.0e-12,
                    rtol=1.0e-12,
                ):
                    raise ValueError(f"{name}: tool pose differs at checkpoint.")
            previous[name] = row
        return previous

    def preflight(self, bcs, first_time, *, dynamic=False, previous=None):
        """Screen free translations and first approach, without advancing history."""
        if previous is None:
            previous = self._previous()
        report = {name: f.review(previous[name]) for name, f in self.contacts.items()}
        free = []
        if not dynamic and all(r["minimum_gap"] is None or r["minimum_gap"] > 0. for r in report.values()):
            fixed = np.zeros_like(self.shell.state.x.array, dtype=bool)
            for bc in bcs:
                fixed[bc.dof_indices()[0]] = True
            for i, axis in enumerate("xyz"):
                _, dofs = self.shell.state.function_space.sub(0).sub(i).collapse()
                if not fixed[dofs].any():
                    free.append(axis)
        for name, face in self.contacts.items():
            row, info = previous[name], report[name]
            warnings = []
            if free:
                info["free_translation_axes"] = list(free)
                warnings.append("All sampled faces are open. Check rigid translation before "
                                "static equilibrium; free flight requires dynamics.")
            if face.pair.force_control is None:
                # Frozen blank and normals: a screening estimate, not a contact event.
                motion = face.pair.position(first_time) - row["position"]
                gap = row["gap"]
                if np.any(~row["outside"] & (gap > 0.) & (row["normal"] @ motion > gap)):
                    info["first_trial_time"] = float(first_time)
                    warnings.append("Prescribed tool motion may cross a gap in the first increment. "
                                    "Reduce the initial increment to resolve first contact.")
            if warnings:
                info["warnings"] = warnings
        return report

    def trial(self, time, previous, *, tangent):
        """Evaluate all pairs at one pose, always from the last accepted history."""
        pending = {}
        for name, face in self.contacts.items():
            travel = float(self.travel.value) if face.pair is self.controlled else None
            pending[name] = face.identity, face.trial(
                time, previous[name], travel=travel, tangent=tangent)
        return pending

    def explicit_trial(self, time, previous, dt, pool, linearize):
        """Overlap independent mesh projections and material blocks.

        Keep all DOLFINx field access, load evaluation and publication on
        the owner thread. A worker never waits for another worker.
        """
        if pool is None or not self.contacts or not all(
                f.projector.tree is not None and _built_in_laws(f.pair)
                for f in self.contacts.values()):
            pending = self.trial(time, previous, tangent=False)
            self.shell.refresh(time=time, dt=dt, _pool=pool, _linearize=linearize)
            return pending

        from concurrent.futures import wait
        jobs = {}
        try:
            for name, face in self.contacts.items():
                x, samples, position = face._pose(time, None)
                job = pool.submit(face_response, face.projector, samples, position,
                                  previous[name], tangent=False)
                jobs[name] = x, position, job
            self.shell.refresh(time=time, dt=dt, _pool=pool, _linearize=linearize)
            pending = {}
            for name, (x, position, job) in jobs.items():
                face = self.contacts[name]
                pending[name] = face.identity, face._finish(x, position, previous[name], job.result())
            return pending
        except BaseException:
            wait(job for _, _, job in jobs.values())
            raise

    def commit(self, pending):
        self.shell._spatial_states = pending
        self.shell._tool_travels.clear()
        self.shell._contact_history.release_except(())
        self._revision = self.shell._revision

    def advance(self, work, bcs, *, time, dt, options):
        shell = self.shell
        previous = self._previous()
        pending = {}
        projection_error = None

        def update():
            nonlocal projection_error, pending
            projection_error = None
            try:
                pending = self.trial(time, previous, tangent=True)
            except ValueError as exc:
                projection_error = exc
                raise

        try:
            if self.controlled is None:
                # Once every tool lifts off, extrapolating the last release
                # increment can accumulate roundoff as spurious plastic flow.
                # Reset only the predictor. Re-evaluate every contact, material
                # and external load, including possible recontact, as usual.
                if self.adaptive and shell._spatial_states and not any(
                    np.any(row["traction"]) for row in previous.values()
                ):
                    shell.state.x.array[:] = shell._accepted_state.x.array
                iterations = shell.solve_increment(
                    work, bcs, time=time, dt=dt, options=options, update_faces=update
                )
            elif self.adaptive:
                from ._coupled_shell_tool import coupled_tool_increment
                ctrl = self.controlled.force_control
                if (options.get("ksp_type") != "preonly" or options.get("pc_type") != "lu"
                        or options.get("snes_type") != "newtonls"
                        or options.get("snes_linesearch_type", "bt") != "bt"
                        or "pc_factor_mat_solver_type" in options
                        or any(k in options for k in ("ksp_rtol", "ksp_atol", "ksp_max_it"))):
                    raise ValueError("Adaptive tool force control uses serial direct LU and Newton backtracking. "
                                     "Use default linear and line search options.")
                target = float(ctrl.target(time))
                if not np.isfinite(target) or target <= 0:
                    raise ValueError("Force-controlled spatial tools require a positive finite target at each solved time.")
                start = float(self.travel.value)
                rate = self._travel_rate
                # Extrapolate only alongside a sheet predictor. Each new load
                # path (including a restart) begins from the accepted pose.
                predicted = start
                if (rate is not None and rate[0] == shell._revision
                        and not np.array_equal(shell.state.x.array, shell._accepted_state.x.array)):
                    predicted += dt * rate[1]
                iterations, _ = coupled_tool_increment(
                    shell, work, bcs, travel=self.travel, reaction=self.reaction,
                    target=target, bracket=ctrl.travel_bounds, predictor=predicted,
                    force_atol=ctrl.force_atol, sheet_atol=options["snes_atol"],
                    time=time, dt=dt, max_iterations=options.get("snes_max_it",50),
                    update_faces=update)
                self._travel_rate = (shell._revision, (float(self.travel.value)-start)/dt)
            else:
                ctrl = self.controlled.force_control
                # The outer root finder restores the committed layer state on
                # every probe. Friction is always read from the same previous row.
                shell.solve_force_controlled_increment(
                    work,
                    bcs,
                    travel=self.travel,
                    reaction=self.reaction,
                    target=float(ctrl.target(time)),
                    bracket=ctrl.travel_bounds,
                    force_atol=ctrl.force_atol,
                    time=time,
                    dt=dt,
                    options={**options, "snes_stol": 0.0, "snes_rtol": 0.0},
                    local_search=True,
                    update_faces=update,
                )
                iterations = None  # only fixed increments support this path
        except Exception as exc:
            # petsc4py can wrap a Python callback failure as error 101.
            if self.adaptive and isinstance(projection_error, AmbiguousProjection):
                from ..diagnostics import ComputationalFailure

                # Only an uncommitted Newton iterate may request a cutback.
                # Invalid initial geometry fails immediately in _previous().
                raise ComputationalFailure(
                    dict(
                        code="AF-SHELL-AMBIGUOUS-PROJECTION",
                        stage="nonlinear_solve",
                        time=float(time),
                        suggestions=["Inspect tool geometry and reduce the increment."],
                    ),
                    str(projection_error),
                ) from exc
            if projection_error is not None and projection_error is not exc:
                raise ValueError(str(projection_error)) from exc
            raise
        self.commit(pending)
        return iterations

    def _accepted(self, name):
        if self._revision != self.shell._revision or name not in self.shell._spatial_states:
            raise ValueError("Read contact from the step that accepted the current state.")
        return self.contacts[name], self.shell._spatial_states[name][1]

    def translation(self, name):
        """Physical pose at the accepted increment, including force-controlled motion."""
        return self._accepted(name)[1]["position"].copy()

    def contact_work(self, name):
        return float(self._accepted(name)[1]["work"])

    def samples(self, name):
        face, data = self._accepted(name)
        return dict(
            cell=face.cells.copy(),
            point=face.q.copy(),
            weight=face.weights.copy(),
            **{k: v.copy() for k, v in data.items() if k not in ("work", "force", "position")},
        )

    def frozen_contact_load(self, name):
        face, data = self._accepted(name)
        field = _field(face.domain, "released_traction", (3,), face.pair.quadrature_degree)
        face.assign(field, data["traction"])
        return loads.shell_face_traction(
            field.function,
            signed_offset=face.offset,
            thickness_mode=face.pair.thickness_mode,
            domain=face.domain,
            measure=face.measure,
            name=f"Release {name}",
        )
