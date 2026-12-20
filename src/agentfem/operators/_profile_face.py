# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Translated planar profiles on the existing precompiled shell face operators."""

from dataclasses import replace
import math

import numpy as np
import ufl

from ..backends._compiled_forms import UnsupportedForm
from ..boundary_models._rounded_corner import RoundedCorner
from ..boundary_models._soft_pressure import ExponentialPressureOverclosure
from ..constitutive.quadrature import _QuadratureExpressionEvaluator
from ._spatial_shell import _FaceForms


def planar_response(pair, points, delta, previous, *, accepted=False):
    """Local traction and its unsymmetric derivative with respect to relative motion."""
    surface = pair.body.surface
    projected = surface.project(points)
    if not projected.all_valid:
        raise ValueError("Profile projection is nonunique.")
    n, gap = projected.normals, projected.signed_gaps
    t = np.column_stack((n[:, 1], -n[:, 0]))
    # The normal turns on the arc and outside the sharp backstop corner.
    # On each straight face the curvature vanishes.
    a, b = ((points - surface.center) @ np.asarray(surface.outward_axes).T).T
    radius = np.where((a > 0) & (b > 0), np.hypot(a, b), np.inf)
    if surface.backstop is not None:
        corner = (a < -surface.backstop) & (b > surface.radius)
        radius[corner] = gap[corner]
    clearance = pair.law.clearance
    penetration = np.maximum(1. - gap / clearance, 0.)
    scale = pair.law.pressure_at_touch / math.expm1(1.)
    exp = np.exp(penetration)
    pressure = scale * penetration * (exp - 1.)
    slope = -scale / clearance * (exp - 1. + penetration * exp)
    jac = (slope[:, None, None] * n[:, :, None] * n[:, None, :]
           + (pressure / radius)[:, None, None] * t[:, :, None] * t[:, None, :])
    force = pressure[:, None] * n
    shear = None
    if pair.friction is not None:
        mu, k = pair.friction.coefficient, pair.friction.tangential_penalty
        trial = previous + k * np.sum(t * delta, axis=1)
        limit = mu * pressure
        shear = previous if accepted else np.clip(trial, -limit, limit)
        # dt/dx = -n (x) t / radius. Include transport of the tangent in
        # both the stick trial and the final vector traction.
        stick = k * (1. - np.sum(n * delta, axis=1) / radius)[:, None] * t
        slide = (np.sign(trial) * mu * slope)[:, None] * n
        ds = np.where((np.abs(trial) < limit)[:, None], stick, slide)
        jac += ((shear / radius)[:, None, None] * n[:, :, None] * t[:, None, :]
                - t[:, :, None] * ds[:, None, :])
        force -= shear[:, None] * t
    if not np.isfinite(force).all() or not np.isfinite(jac).all():
        raise ValueError("Nonfinite profile response.")
    return force, jac, shear


class ProfileFace(_FaceForms):
    """Supply point values, derivatives and work to the common shell transaction."""

    def __init__(self, shell, pair, test, history, source):
        if (not isinstance(pair.body.surface, RoundedCorner)
                or not isinstance(pair.law, ExponentialPressureOverclosure)
                or (pair.friction is not None and np.ndim(pair.friction.tangential_penalty) != 0)):
            raise UnsupportedForm("Installed profiles require a rounded corner, exponential pressure "
                                  "and optional scalar penalty Coulomb friction.")
        self.axes = list(pair.axes)
        ctrl = pair.force_control
        self.schedule = pair.body.motion_schedule
        self.axis = np.asarray(ctrl.direction if ctrl else self.schedule.motion.translation
                               if self.schedule else (0., 0.))
        if ctrl:
            direction = np.zeros(3)
            direction[self.axes] = self.axis
            ctrl = replace(ctrl, direction=tuple(direction))
        super().__init__(shell, test, pair.signed_offset, "fixed_nominal", ctrl)
        self.source = self.travel if ctrl else source
        self.pair, self.history = pair, history
        self.weights = self.anchor.owned_physical_weights()
        self.current = _QuadratureExpressionEvaluator.create(self.face, self.anchor, value_shape=(3,))
        old = ufl.replace(self.face, {shell.state: shell._accepted_state})
        self.committed = _QuadratureExpressionEvaluator.create(old, self.anchor, value_shape=(3,))
        self.old_position = np.zeros(2)

    def position(self):
        return self.axis * (float(self.source.value) if self.source is not None else 0.)

    def response(self, x, position, *, accepted=False):
        previous = None
        points = x[:, self.axes] - position
        delta = 0.
        if self.history is not None:
            previous = self.history.state.committed["shear"].values.reshape(-1)
            delta = np.zeros_like(points) if accepted else points - self.old_points
        local, jac, shear = planar_response(self.pair, points, delta, previous, accepted=accepted)
        force = np.zeros_like(x)
        force[:, self.axes] = local
        return force, jac, shear

    def begin(self, record, time):
        initial = self.schedule.factor_at(time) if self.schedule else 0.
        pose = self.axis * initial
        if record:
            pose = np.asarray(record.get("position", self.axis * record.get("travel", initial)))
        self.old_position = pose
        self.old_points = self.committed.evaluate()[:, self.axes] - pose

    def refresh(self):
        x = self.current.evaluate()
        f, jac, self.shear = self.response(x, self.position())
        tangent = np.zeros((len(x), 3, 3))
        tangent[:, np.asarray(self.axes)[:, None], self.axes] = jac
        self.force.assign(f)
        self.anchor.assign(x)
        self.jac.assign(tangent)
        if self.travel is not None:
            self.travel_anchor.value = float(self.travel.value)

    def evaluate(self):
        return self.shear

    def previous(self, record, time):
        if record and "work" in record:
            return record["work"], record["planar_force"], record["position"]
        force, _, _ = self.response(self.committed.evaluate(), self.old_position, accepted=True)
        return 0., self.weights @ force[:, self.axes], self.old_position

    def advance(self, previous):
        from ..boundary_models.contact_work import _translation_work
        total, old_force, old_position = previous
        force = self.weights @ self.force.values[:, self.axes]
        total += _translation_work(old_force, force, old_position, self.position())
        if not np.isfinite(total):
            raise ValueError("Nonfinite profile work.")
        return {"work": total, "planar_force": force.tolist()}

    def accepted(self):
        x = self.committed.evaluate()
        return x, self.response(x, self.position(), accepted=True)[0]


def frozen_force(shell, test, load):
    """The dead traction varies only by the load amplitude, never by the trial state."""
    face = _FaceForms(shell, test, load.signed_offset, load.thickness_mode)
    source = getattr(load.value, "function_space", None)
    target = face.force.function.function_space
    if (source is None or source.mesh is not target.mesh
            or source.ufl_element() != target.ufl_element()
            or source.dofmap.bs != target.dofmap.bs
            or not np.array_equal(source.dofmap.list, target.dofmap.list)
            or load.measure != face.measure):
        raise UnsupportedForm("Installed shell release requires matching whole-face quadrature.")
    return face


def bind_frozen(faces, loads, test, scale):
    if not hasattr(faces, "_frozen"):
        raise UnsupportedForm("Use a separate release step for installed frozen shell tractions.")
    for load in loads:
        face = frozen_force(faces.shell, test, load)
        faces._frozen.append((face, load, scale))
        faces.work += face.work
