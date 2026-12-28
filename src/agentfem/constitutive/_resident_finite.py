# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Total-Lagrangian solid materials. All trial decisions remain on the device."""

from math import log

import numpy as np

from .._cohesive_arrays import secant_damage
from ._resident_material import _Plan, _points, _trace
from .fiber_damage import FiberDamageProperties, MatrixDamageProperties
from .stability import FirstPiolaTangentEnvelope


_MIN, _MAX = .5, 2.
_MAX_STRAIN = .5 * (_MAX**2 - 1.)
_TOL = 128 * np.finfo(float).eps


def _cofactor(xp, f):
    cross = np.cross if xp is np else xp.linalg.cross
    return xp.stack((cross(f[:, 1], f[:, 2]), cross(f[:, 2], f[:, 0]),
                     cross(f[:, 0], f[:, 1])), axis=1)


def _det(f, cofactor):
    return (f[:, 0] * cofactor[:, 0]).sum(axis=1)


def _positive(xp, a):
    """Positive LDLᵀ pivots of each 3x3 symmetric matrix, without host decisions."""
    d0 = a[:, 0, 0]
    inv0 = 1. / xp.where(d0 > 0., d0, 1.)
    d1 = a[:, 1, 1] - inv0 * a[:, 1, 0]**2
    off = a[:, 2, 1] - inv0 * a[:, 2, 0] * a[:, 1, 0]
    d2 = a[:, 2, 2] - inv0 * a[:, 2, 0]**2 - off**2 / xp.where(d1 > 0., d1, 1.)
    return (d0 > 0.) & (d1 > 0.) & (d2 > 0.)


def _geometry(xp, eye, gradient):
    """Guard arithmetic before any division/log and keep the original failure flag."""
    bounded = (abs(gradient) <= _MAX + _TOL).all(axis=(1, 2))
    f = xp.where(bounded[:, None, None], gradient, eye)
    cof = _cofactor(xp, f)
    j = _det(f, cof)
    c = f.swapaxes(1, 2) @ f
    # Both inequalities are spectral, independent of the observer. A small
    # roundoff pad includes rotations of stretches on the exact boundary.
    valid = (bounded & (j > 0.)
             & _positive(xp, c - (_MIN**2 - _TOL) * eye)
             & _positive(xp, (_MAX**2 + _TOL) * eye - c))
    return f, c - eye, cof, xp.where(valid, j, 1.), valid


def polar(xp, eye, gradient):
    """Right polar factors without an eigensolver or singular-vector derivatives.

    For every singular value s in [1/2, 2] Newton's transform s <- (s + 1/s)/2
    squares (s-1)/(s+1). Six iterations bound its magnitude by (1/3)^64.
    The invariant-based stress path needs no polar iteration.
    """
    f, _, _, _, valid = _geometry(xp, eye, gradient)
    r = xp.where(valid[:, None, None], f, eye)
    for _ in range(6):
        cof = _cofactor(xp, r)
        r = .5 * (r + cof / _det(r, cof)[:, None, None])
    u = r.swapaxes(1, 2) @ f
    return r, .5 * (u + u.swapaxes(1, 2)), valid.all()


def _matrix_energy(xp, h, j, mu, lame):
    """mu/2 * (tr(C-I) - log det C) + lambda/8 * (log det C)^2.

    With H=C-I and t=det(C)-1 the cancellation-prone first bracket is
    t-log1p(t)-tr(cof H)-det H. Keep the quadratic limit at small strain.
    """
    cof = _cofactor(xp, h)
    tail = _trace(cof) + _det(h, cof)
    trace = _trace(h)
    t = trace + tail
    # Under large compression t approaches -1. Use J directly there.
    ln = xp.where(abs(t) < .1, xp.log1p(t), 2. * xp.log(j))
    series = t*t*(.5 + t*(-1/3 + t*(.25 + t*(-.2 + t/6))))
    bracket = xp.where(abs(t) < .001, series - tail, trace - ln)
    return .5 * mu * bracket + .125 * lame * ln**2


def _envelope(matrix, damage):
    # For ||dF||_F=1 and A=F^-T, dP = mu dF + lambda (A:dF) A
    # + (mu-lambda log J) A dF^T A. Bound ||A||_2 <= 1/min_stretch.
    lame = abs(float(matrix.lambda_))
    mu = float(matrix.mu)
    max_log = 3. * max(abs(log(_MIN)), abs(log(_MAX)))
    bound = mu + (3. * lame + mu + lame * max_log) / _MIN**2
    source = "Neo-Hookean inverse stretch and tensile fiber slope bounds"
    if type(damage) is FiberDamageProperties:
        # P_i = q(e) F a ⊗ a. Bound |q| by the peak and |q'| by the
        # larger elastic/softening slope. Unloading secants are <= k.
        start, end = damage.strain_limits()
        slope = np.maximum(1., start / (end - start))
        stretch2 = 1. + 2. * np.minimum(end, _MAX_STRAIN)
        bound += np.sum(damage.stiffness * (np.minimum(start, _MAX_STRAIN) + slope * stretch2))
    elif type(damage) is MatrixDamageProperties:
        # ||P0||² <= 2 psi0 C on the stretch domain. On the active branch
        # r d'(r) <= rf/(rf-r0). See docs/internal/resident_materials.md.
        start, end = damage.strain_limits()
        c = mu * (1. + 1./_MIN**2) + 3.*lame/_MIN**2
        bound += c * (end/(end-start))
        source = "Neo-Hookean energy-gradient and matrix secant slope bounds"
    return FirstPiolaTangentEnvelope(bound, bound, _MIN, _MAX, source)


class _Secant:
    """Shared irreversible scalar evolution, one or several channels per point."""

    def __init__(self, law, xp, upload, maximum):
        self.xp = xp
        self.maximum = maximum
        self.failure = upload(np.asarray(law.failure_energy))
        self.start, self.end = (upload(np.asarray(x)) for x in law.strain_limits())

    def _state(self, peak):
        # On the softening branch dD = (k e²/2) dd = Gf de/(ef-e0).
        d = secant_damage(self.xp, peak, self.start, self.end)
        active = peak.clip(self.start, self.end) - self.start
        dissipated = self.failure * (active / (self.end - self.start))
        return d, dissipated

    def valid(self, history):
        peak, d, dissipated = history
        target, energy = self._state(peak)
        return _points((peak >= 0.) & (peak <= self.maximum * (1. + _TOL))
                       & (d >= 0.) & (d <= 1.) & (abs(d - target) <= _TOL)
                       & (dissipated >= 0.) & (dissipated <= self.failure)
                       & (abs(dissipated - energy) <= _TOL * self.failure))

    def advance(self, e, history):
        previous, old_d, old_energy = history
        peak = self.xp.maximum(e, previous)
        damage, energy = self._state(peak)
        d = self.xp.maximum(damage, old_d)
        dissipated = self.xp.maximum(energy, old_energy)
        return peak, d, dissipated

    def slope(self, e, previous):
        # Linearize the active branch only. A return to a previous peak
        # uses the frozen unloading secant. Failure is an inactive branch.
        active = (e > previous) & (e > self.start) & (e < self.end)
        safe = self.xp.where(active, e, 1.)
        slope = (self.end / (self.end - self.start)) * (self.start / safe) / safe
        return self.xp.where(active, slope, 0.)


class _Fibers(_Secant):
    def __init__(self, law, xp, upload):
        super().__init__(law, xp, upload, _MAX_STRAIN)
        self.axes = upload(np.asarray(law.directions))
        self.k = upload(np.asarray(law.stiffness))

    def _strain(self, h):
        return (.5 * ((self.axes @ h) * self.axes).sum(axis=2)).clip(0., None)

    def trial(self, f, h, history, direction):
        e = self._strain(h)
        updated = self.advance(e, history)
        secant = 1. - updated[1].clip(0., 1.)
        q = secant * self.k * e
        s = self.axes.T @ (q[:, :, None] * self.axes)
        action = None
        if direction is not None:
            de = ((f @ self.axes.T) * (direction @ self.axes.T)).sum(axis=1)
            dq = self.k * (secant - e * self.slope(e, history[0])) * de
            dq = self.xp.where(e > 0., dq, 0.)
            action = direction @ s + f @ (self.axes.T @ (dq[:, :, None] * self.axes))
        return f @ s, updated, action

    def energy(self, h, history):
        stored = .5 * (1. - history[1].clip(0., 1.)) * self.k * self._strain(h)**2
        return stored.sum(axis=1)


class _Matrix(_Secant):
    def __init__(self, law, xp, upload):
        self.mu = float(law.matrix.mu)
        # Maximize each nonnegative summand separately over the same domain.
        shape = max(s*s - 1. - 2.*log(s) for s in (_MIN, _MAX))
        ln = 3. * max(abs(log(_MIN)), abs(log(_MAX)))
        maximum = (3.*shape + law.matrix.lambda_/self.mu * ln**2)**.5
        super().__init__(law, xp, upload, maximum)

    def trial(self, value, stress, history, direction, action):
        r = self.xp.sqrt(2. * value.clip(0., None) / self.mu)
        updated = self.advance(r, history)
        secant = (1. - updated[1].clip(0., 1.))[:, None, None]
        if direction is not None:
            dr = (stress*direction).sum(axis=(1, 2)) / self.mu / self.xp.where(r > 0., r, 1.)
            dd = self.slope(r, history[0]) * dr
            action = secant * action - dd[:, None, None] * stress
        return secant * stress, updated, action


def finite_material(law, xp, eye, upload, count):
    damage = law if type(law) in (FiberDamageProperties, MatrixDamageProperties) else None
    matrix = law if damage is None else damage.matrix
    envelope = _envelope(matrix, damage)
    mu, lame = float(matrix.mu), float(matrix.lambda_)
    fibers, bulk, layout = None, None, ()
    if type(law) is FiberDamageProperties:
        fibers = _Fibers(damage, xp, upload)
        layout = tuple((name, (count, len(damage.directions))) for name in
                       ("peak_strain", "damage", "dissipated_energy"))
    elif type(law) is MatrixDamageProperties:
        bulk = _Matrix(damage, xp, upload)
        layout = tuple((name, (count,)) for name in
                       ("peak_equivalent_strain", "damage", "dissipated_energy"))

    def trial(gradient, history, dt, direction):
        f, h, cof, j, valid = _geometry(xp, eye, gradient)
        inverse_t = cof / j[:, None, None]
        pressure = (lame * xp.log(j))[:, None, None]
        stress = mu * (f - inverse_t) + pressure * inverse_t
        updated, action = (), None
        if direction is not None:
            trace = (inverse_t * direction).sum(axis=(1, 2))
            action = (mu * direction + (lame * trace)[:, None, None] * inverse_t
                      + (mu-pressure) * (inverse_t @ direction.swapaxes(1, 2) @ inverse_t))
        if fibers is not None:
            extra, updated, delta = fibers.trial(f, h, history, direction)
            stress = stress + extra
            valid = valid & fibers.valid(history)
            if direction is not None:
                action = action + delta
        if bulk is not None:
            value = _matrix_energy(xp, xp.where(valid[:, None, None], h, 0.), j, mu, lame)
            stress, updated, action = bulk.trial(value, stress, history, direction, action)
            valid = valid & bulk.valid(history) & (value >= -_TOL * mu) & xp.isfinite(value)
        return stress, updated, valid, action

    def energy(gradient, history):
        _, h, _, j, valid = _geometry(xp, eye, gradient)
        h = xp.where(valid[:, None, None], h, 0.)
        value = _matrix_energy(xp, h, j, mu, lame)
        if fibers is not None:
            value = value + fibers.energy(h, history)
            valid = valid & fibers.valid(history)
        if bulk is not None:
            valid = valid & bulk.valid(history) & (value >= -_TOL * mu)
            value = (1.-history[1].clip(0., 1.)) * value.clip(0., None)
        return xp.where(valid, value, float("nan"))

    return _Plan(xp, eye, count, law.as_dict(), envelope.positive_modulus, layout, trial,
                 envelope=envelope, energy=energy)
