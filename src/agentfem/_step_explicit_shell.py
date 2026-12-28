# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit dynamics of a flat plastic blank against translating tools."""
import math
from numbers import Integral, Real

import numpy as np
from dolfinx import fem, has_petsc

from . import amplitudes
from ._step_plastic_shell import _ShellStage
from .interactions import ShellSurfaceContact
from .time._spatial_inertia import SpatialInertia


def _refined_clock(initial, breaks, accepted):
    """Integer ticks keep all previous time stations exact on each finer grid."""
    dt, steps = initial
    offset = last = 0
    if not isinstance(breaks, (list, tuple)):
        raise ValueError("Invalid explicit refinement history.")
    for index in breaks:
        if type(index) is not int or not last < index <= accepted or index >= steps:
            raise ValueError("Refine once at an accepted interior increment.")
        dt *= .5
        steps = 2*steps - index
        offset = 2*offset + index
        if not dt or steps+offset >= 2**53:
            raise ValueError("Explicit refinement exceeds clock precision.")
        last = index
    return dt, steps, offset


def unsupported(model, request):
    shell = request.target
    if any(request.option(key) is not None for key in ("K", "F", "solver_options", "material")):
        return "Use the shell residual and registered loads without solver overrides."
    if (model.domain is not shell.section.domain or model.domain.comm.size != 1
            or model.domain.topology.cell_name() != "quadrilateral"
            or shell._local_translation is not None or shell._reference_position is not None):
        return "Use one rank and a flat Q1 plastic shell without local_gradients."
    if not has_petsc:
        return "Explicit shell inertia needs a JIT-enabled installation; no precompiled route yet."
    mode = None
    for pair in model.boundary_models:
        if not isinstance(pair, ShellSurfaceContact) or pair.force_control is not None:
            return "Use prescribed translating shell_surface tools."
        if mode is not None and pair.thickness_mode != mode:
            return "Use one thickness_mode for all tools on a shell."
        mode = pair.thickness_mode
    dt = request.option("dt")
    auto = isinstance(dt, str) and dt == "auto"
    duration = request.option("duration")
    if (request.option("steps") is None) == (duration is None) or (duration is not None and not auto):
        return "Provide either steps or a positive duration with dt='auto'."
    from .time.mass_scaling import FixedMassScaling, _InitialTangentScaling
    scaling = request.option("mass_scaling")
    by_tangent = isinstance(scaling, _InitialTangentScaling)
    if scaling is not None and not by_tangent and (
            not isinstance(scaling, FixedMassScaling) or scaling.factor.ndim):
        return "Use uniform FixedMassScaling or InitialMassScaling.from_tangent for a shell."
    if auto or by_tangent:
        from .constitutive._hill48 import HillPointMaterial
        from .constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
        if type(shell.section.material) not in (HillPointMaterial, FiniteStrainJ2Logarithmic):
            return "Automatic shell planning needs Hill48 or logarithmic J2. Supply numeric dt and steps without scaling."
    for name in ("density", "duration" if duration is not None else "steps", "dt"):
        if name == "dt" and auto:
            continue
        value = request.option(name)
        if (isinstance(value, bool) or not isinstance(value, Integral if name == "steps" else Real)
                or not math.isfinite(value) or value <= 0):
            return f"Specify positive {name} for central difference (steps must be integral)."
    if model.loads and request.option("amplitude") is None:
        return "Specify the reference load amplitude over the step fraction."
    if not model.loads and request.option("amplitude") is not None:
        return "Prescribe motion on the tools; amplitude only scales registered loads."
    return None


class ExplicitShellStep(_ShellStage):
    """One owner of time, velocities and energy; the shell owns layer and face history."""

    def __init__(self, model, request):
        super().__init__(model, request)
        shell = self.shell
        if shell.accepted_increment or np.any(shell.state.x.array):
            raise ValueError("Construct on a fresh shell, then restore a dynamic checkpoint.")
        self.name = request.option("name") or "explicit_plastic_shell"
        dt = request.option("dt")
        self.density = float(request.option("density"))
        self.amplitude = (amplitudes.as_amplitude(request.option("amplitude"))
                          if model.loads else amplitudes.constant(1.))
        self._bind_work(dynamic=True)
        self.inertia = mass = SpatialInertia(shell, self.density, self.bcs, request.option("mass_scaling"))
        self.stability = mass.screen(shell, self.contacts, None if dt == "auto" else float(dt), self.density)
        duration = request.option("duration")
        limit = self.stability.selected
        if mass.plan is not None:
            limit = min(limit, mass.plan["target_increment"])
        if duration is None:
            self.dt = limit if dt == "auto" else float(dt)
            self.steps = int(request.option("steps"))
        else:
            from .time.stability import _uniform_increments
            self.steps, self.dt = _uniform_increments(duration, limit)
        self._initial_grid = self.dt, self.steps
        self._halvings, self._offset = (), 0
        self._advancing = False
        from .backends._compiled_forms import compile_integral
        space = shell.state.function_space
        self._internal = compile_integral(shell.residual, space)
        self._external = compile_integral(self.work, space) if model.loads or self.contacts else None
        self._revision = shell._revision
        self._last_sections = None
        self.state = mass.method.state
        v = self.state.v.x.array
        velocity = request.option("initial_velocity")
        if velocity is not None:
            if isinstance(velocity, fem.Function) and velocity.function_space == shell.state.function_space:
                v[:] = velocity.x.array
            else:
                data = np.asarray(velocity)
                if data.shape != (3,) or data.dtype.kind not in "iuf":
                    raise ValueError("Provide a three-vector or mixed shell velocity Function.")
                v[mass.u] = data
            if np.any(v[~mass.free]) or not np.isfinite(v).all():
                raise ValueError("Initial velocity conflicts with supports or is not finite.")
        self._previous = self._faces._previous()
        for name, face in self.contacts.items():
            face.assign(face.force, self._previous[name]["traction"])
        self._forces = self._evaluate()
        self.state.a.x.array[:] = (self._forces[1]-self._forces[0])*mass.method.inv_mass
        if not np.isfinite(self.state.a.x.array).all():
            raise ValueError("Invalid initial acceleration.")
        self._energy = mass.energy(shell.state.x.array, v)
        self._energy.update(initial_kinetic=self._energy["kinetic"], internal_work=0., external_work=0.)
        from .provenance import content_fingerprint
        self._identity = content_fingerprint(dict(
            dt=self.dt, steps=self.steps, density=self.density, inertia=mass.scaled.identity,
            supports=np.flatnonzero(~mass.free).tolist(), velocity=v.tolist(),
            amplitude=self.amplitude.summary(), loads=[load.summary() for load in model.loads],
            tools={k: f.identity for k, f in self.contacts.items()}))

    def _evaluate(self):
        u = self.shell.state.x.array
        def force(form):
            if form is None:
                return np.zeros_like(u)
            return self.inertia.spatial(u, fem.assemble_vector(form).array.copy())
        return force(self._internal), force(self._external)

    def contact_preflight(self):
        return self._faces.preflight(self.bcs, self.shell.accepted_time+self.dt,
                                     dynamic=True, previous=self._previous)

    def recheck_stability(self):
        """Inspect the accepted tangent and full tool budget without changing dt."""
        shell = self.shell
        if self._revision != shell._revision or not np.array_equal(shell.state.x.array, self.state.u.x.array):
            raise ValueError("Stability review needs the step's accepted shell state.")
        if not shell.accepted_increment:
            return self.stability
        shell.section._complete_tangent()
        section = shell.section.transaction
        for key in ("resultants", "tangent"):
            if not np.array_equal(section.committed[key].values, section.trial[key].values):
                raise ValueError("Cannot review an uncommitted section.")
        return self.inertia.recheck(shell, self.stability.safety_factor)

    def halve_time_step(self):
        """Halve all remaining increments in place, without replay or mass scaling.

        Call between solves, once per accepted interior increment. The actual
        accepted count is unchanged. Read steps again for the new end index.
        """
        if (self._revision != self.shell._revision or self._advancing
                or not np.array_equal(self.state.u.x.array, self.shell.state.x.array)):
            raise ValueError("Refine between solves at an accepted increment.")
        index = self.shell.accepted_increment
        breaks = (*self._halvings, index)
        self.dt, self.steps, self._offset = _refined_clock(self._initial_grid, breaks, index)
        self._halvings = breaks

    @property
    def energy(self):
        """Whole-step energy. Internal work includes irreversible deformation."""
        return self._energy.copy()

    def summary(self):
        inertia = self.inertia.scaled.summary()
        if self.inertia.plan is not None:
            inertia["plan"] = self.inertia.plan.copy()
        inertia["numerical_inertia_per_axis"] = inertia["numerical_mass"]*self.shell.section.thickness**2/12
        return dict(name=self.name, kind="explicit_plastic_shell", steps=self.steps, dt=self.dt,
                    initial_dt=self._initial_grid[0], halved_after=list(self._halvings),
                    density=self.density, inertia=inertia, initial_screen=self.stability.summary(),
                    boundaries=tuple(self.contacts), loads=self.load_names,
                    last_step_sections=None if self._last_sections is None else self._last_sections.copy(),
                    amplitude=self.amplitude.summary(), energy=self.energy)

    def _advance(self, index, pool=None, *, linearize=True):
        shell, mass, s = self.shell, self.inertia, self.state
        if shell._revision != self._revision or not np.array_equal(shell.state.x.array, s.u.x.array):
            raise RuntimeError("Shell changed outside the explicit step.")
        tick = index+self._offset
        dt, t = self.dt, tick*self.dt
        scale = float(self.amplitude(tick/(self.steps+self._offset)))
        if not math.isfinite(scale) or not shell.accepted_time < t < math.inf:
            raise ValueError("Invalid load amplitude or time.")
        trial = mass.predict(dt)
        previous_scale = float(self.scale.value)
        try:
            self.scale.value = scale
            shell.state.x.array[:] = trial
            pending = self._faces.explicit_trial(t, self._previous, dt, pool, linearize)
            forces = self._evaluate()
            mass.method.solve_acceleration(forces[0]-forces[1])
            mass.method.update_velocity(dt)
            v = s.v_next.x.array
            energy = mass.energy(trial, v)
            energy["initial_kinetic"] = self._energy["initial_kinetic"]
            for key, old, new in zip(("internal_work", "external_work"), self._forces, forces):
                energy[key] = self._energy[key] + .5*dt*float((old+new) @ s.v_mid.x.array)
            if not np.isfinite(list(energy.values())).all() or not np.isfinite(trial).all():
                raise ValueError("Nonfinite explicit shell trial.")
        except (Exception, KeyboardInterrupt):
            shell.state.x.array[:] = shell._accepted_state.x.array
            shell.section.rollback()
            self.scale.value = previous_scale
            for name, face in self.contacts.items():
                face.assign(face.force, self._previous[name]["traction"])
            raise
        # Do not allow a checkpoint across a partially committed generation.
        self._revision = None
        shell._accept_current(t)
        mass.method.advance_state()
        self._faces.commit(pending)
        self._previous = {name: row for name, (_, row) in pending.items()}
        self._forces, self._energy = forces, energy
        fused = shell.section._fused_points
        self._last_sections = dict(fused=fused, standard=shell.section.reference_field.point_count-fused)
        self._revision = shell._revision

    def solve(self, *, accepted=None, until=None, workers=1):
        """Advance whole steps. Workers share point blocks and mesh contact, never MPI or assembly."""
        from contextlib import nullcontext
        from concurrent.futures import ThreadPoolExecutor

        if isinstance(workers, bool) or not isinstance(workers, Integral) or not 1 <= workers <= 16:
            raise ValueError("Expected 1 to 16 shell workers.")
        last = self.steps if until is None else until
        if (isinstance(last, bool) or not isinstance(last, Integral)
                or not self.shell.accepted_increment <= last <= self.steps):
            raise ValueError("Expected an absolute increment in the remaining step.")
        if self._advancing:
            raise ValueError("Explicit solve already in progress.")
        # A live load function can inspect the accepted material fields.
        defer = (accepted is None and self.amplitude.serializable
                 and all(a.serializable for face in self.contacts.values()
                         for a in face.pair.translation or ()))
        self._advancing = True
        try:
            with (ThreadPoolExecutor(int(workers)) if workers > 1 else nullcontext()) as pool:
                for index in range(self.shell.accepted_increment+1, last+1):
                    # The endpoint and every callback see a complete section.
                    self._advance(index, pool, linearize=not defer or index == last)
                    if accepted is not None:
                        accepted(self.shell, (index+self._offset)/(self.steps+self._offset))
        finally:
            self._advancing = False
            if self._revision is not None:
                try:
                    self.shell.section._complete_tangent()
                except BaseException:
                    self._revision = None
                    raise
        return self.shell.state

    def _motion_fields(self):
        fields = dict(velocity=self.state.v.copy(), acceleration=self.state.a.copy())
        for name, values in zip(("internal", "external"), self._forces):
            fields[name] = self.state.u.copy()
            fields[name].x.array[:] = values
        return fields

    def save(self, path, *, path_identity):
        """Publish full-time kinematics and work in the shell's atomic generation."""
        if self.shell._revision != self._revision or not self.shell.accepted_increment:
            raise ValueError("Save a current accepted dynamic increment.")
        data = dict(identity=self._identity, dt=self.dt, energy=self._energy,
                    halved_after=list(self._halvings))
        return self.shell._save(path, path_identity=path_identity, motion=(self._motion_fields(), data))

    def load(self, path, *, path_identity):
        """Restore at a whole step; the next kick uses v_n + dt/2 a_n."""
        if self.shell.accepted_increment:
            raise ValueError("Restore into a fresh explicit shell step.")
        fields, energy = self._motion_fields(), {}
        breaks = []

        def validate(record, spatial):
            data, index = record["motion"], record["increment"]
            history = data.get("halved_after", ())
            dt, steps, offset = _refined_clock(self._initial_grid, history, index)
            if (data["identity"] != self._identity or data["dt"] != dt
                    or not 0 < index <= steps or record["time"] != (index+offset)*dt
                    or set(spatial) != set(self.contacts) or set(data["energy"]) != set(self._energy)
                    or not all(math.isfinite(x) for x in data["energy"].values())
                    or not all(np.isfinite(f.x.array).all() for f in fields.values())):
                raise ValueError("Incompatible explicit shell history or inertia.")
            for name, (identity, row) in spatial.items():
                face = self.contacts[name]
                if (identity != face.identity or len(row["x"]) != len(face.index)
                        or not np.array_equal(row["position"], face.pair.position(record["time"]))):
                    raise ValueError("Incompatible explicit shell tool state.")
            energy.update(data["energy"])
            breaks.extend(history)

        self.shell._load(path, path_identity=path_identity, motion=(fields, validate))
        self.dt, self.steps, self._offset = _refined_clock(
            self._initial_grid, breaks, self.shell.accepted_increment)
        self._halvings = tuple(breaks)
        s = self.state
        s.u.x.array[:] = self.shell.state.x.array
        s.v.x.array[:] = fields["velocity"].x.array
        s.a.x.array[:] = fields["acceleration"].x.array
        s.v_mid.x.array[:] = s.v.x.array - .5*self.dt*s.a.x.array
        self._energy = energy
        self._forces = tuple(fields[k].x.array.copy() for k in ("internal", "external"))
        self._previous = self._faces._previous()
        self._faces._revision = self._revision = self.shell._revision
