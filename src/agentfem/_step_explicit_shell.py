# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-step dynamics of a flat plastic blank against translating tools."""
import math
from numbers import Integral, Real

import numpy as np
from dolfinx import fem, has_petsc

from . import amplitudes
from ._step_plastic_shell import _ShellStage
from .interactions import ShellSurfaceContact
from .time._spatial_inertia import SpatialInertia


def unsupported(model, request):
    shell = request.target
    if any(request.option(key) is not None for key in ("K", "F", "solver_options")):
        return "Use the shell residual and registered loads without solver overrides."
    if (model.domain is not shell.section.domain or model.domain.comm.size != 1
            or model.domain.topology.cell_name() != "quadrilateral"
            or shell._local_translation is not None or shell._reference_position is not None):
        return "Use one rank and a flat Q1 plastic shell without local_gradients."
    if not has_petsc:
        return "Explicit shell inertia needs a JIT-enabled installation; no precompiled route yet."
    for pair in model.boundary_models:
        if (not isinstance(pair, ShellSurfaceContact) or pair.force_control is not None
                or pair.thickness_mode != "fixed_nominal"):
            return "Use prescribed translating shell_surface tools with fixed_nominal offsets."
    for name in ("density", "dt", "steps"):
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
        self.dt = float(request.option("dt"))
        self.steps = int(request.option("steps"))
        self.density = float(request.option("density"))
        self.amplitude = (amplitudes.as_amplitude(request.option("amplitude"))
                          if model.loads else amplitudes.constant(1.))
        self._bind_work(dynamic=True)
        self.inertia = mass = SpatialInertia(shell, self.density, self.bcs, request.option("mass_scaling"))
        self.stability = mass.screen(shell, self.contacts, self.dt, self.density)
        from .backends._compiled_forms import compile_integral
        space = shell.state.function_space
        self._internal = compile_integral(shell.residual, space)
        self._external = compile_integral(self.work, space) if model.loads or self.contacts else None
        self._revision = shell._revision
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

    @property
    def energy(self):
        """Whole-step energy. Internal work includes irreversible deformation."""
        return self._energy.copy()

    def summary(self):
        inertia = self.inertia.scaled.summary()
        inertia["numerical_inertia_per_axis"] = inertia["numerical_mass"]*self.shell.section.thickness**2/12
        return dict(name=self.name, kind="explicit_plastic_shell", steps=self.steps, dt=self.dt,
                    density=self.density, inertia=inertia, initial_screen=self.stability.summary(),
                    boundaries=tuple(self.contacts), loads=self.load_names,
                    amplitude=self.amplitude.summary(), energy=self.energy)

    def _advance(self, index):
        shell, mass, s = self.shell, self.inertia, self.state
        if shell._revision != self._revision or not np.array_equal(shell.state.x.array, s.u.x.array):
            raise RuntimeError("Shell changed outside the explicit step.")
        dt, t = self.dt, index*self.dt
        scale = float(self.amplitude(index/self.steps))
        if not math.isfinite(scale) or not shell.accepted_time < t < math.inf:
            raise ValueError("Invalid load amplitude or time.")
        self.scale.value = scale
        trial = mass.predict(dt)
        shell.state.x.array[:] = trial
        try:
            pending = self._faces.trial(t, self._previous, tangent=False)
            shell.refresh(time=t, dt=dt)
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
            shell._accept_current(t)
        except Exception:
            shell.state.x.array[:] = shell._accepted_state.x.array
            shell.section.rollback()
            raise
        mass.method.advance_state()
        self._faces.commit(pending)
        self._previous = {name: row for name, (_, row) in pending.items()}
        self._forces, self._energy = forces, energy
        self._revision = shell._revision

    def solve(self, *, accepted=None, until=None):
        last = self.steps if until is None else until
        if (isinstance(last, bool) or not isinstance(last, Integral)
                or not self.shell.accepted_increment <= last <= self.steps):
            raise ValueError("Expected an absolute increment in the remaining step.")
        for index in range(self.shell.accepted_increment+1, last+1):
            self._advance(index)
            if accepted is not None:
                accepted(self.shell, index/self.steps)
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
        data = dict(identity=self._identity, dt=self.dt, energy=self._energy)
        return self.shell._save(path, path_identity=path_identity, motion=(self._motion_fields(), data))

    def load(self, path, *, path_identity):
        """Restore at a whole step; the next kick uses v_n + dt/2 a_n."""
        if self.shell.accepted_increment:
            raise ValueError("Restore into a fresh explicit shell step.")
        fields, energy = self._motion_fields(), {}

        def validate(record, spatial):
            data, index = record["motion"], record["increment"]
            if (data["identity"] != self._identity or data["dt"] != self.dt
                    or not 0 < index <= self.steps or record["time"] != index*self.dt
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

        self.shell._load(path, path_identity=path_identity, motion=(fields, validate))
        s = self.state
        s.u.x.array[:] = self.shell.state.x.array
        s.v.x.array[:] = fields["velocity"].x.array
        s.a.x.array[:] = fields["acceleration"].x.array
        s.v_mid.x.array[:] = s.v.x.array - .5*self.dt*s.a.x.array
        self._energy = energy
        self._forces = tuple(fields[k].x.array.copy() for k in ("internal", "external"))
        self._previous = self._faces._previous()
        self._faces._revision = self._revision = self.shell._revision
