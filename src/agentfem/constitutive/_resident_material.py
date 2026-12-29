# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Resident FP64 trials for initially unstressed 3D solids.

Small strain uses total tensor strain and Cauchy stress. Finite strain uses
the total deformation gradient and first Piola stress, both in the reference
formulation. Time and stress units follow the law. No assembled tangent is
needed here. History ownership, acceptance and checkpoint I/O stay with the
procedure. A trial never writes into its inputs, even on rejection.
"""

from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite

import numpy as np

from . import _j2_batch as j2


def _trace(tensor):
    return tensor[..., 0, 0] + tensor[..., 1, 1] + tensor[..., 2, 2]


def _points(mask):
    if mask.ndim == 1:
        return mask
    # NumPy's contiguous all-pass reduction avoids many tiny row reductions.
    # Never inspect a device scalar or short-circuit an exceptional batch.
    if isinstance(mask, np.ndarray) and len(mask) >= 512 and mask.all():
        return np.ones(len(mask), dtype=bool)
    return mask.reshape(len(mask), -1).all(axis=1)


def _symmetric(tensor):
    if isinstance(tensor, np.ndarray) and len(tensor) >= 512:
        valid = ((abs(tensor[..., 0, 1] - tensor[..., 1, 0]) <= 1.e-12)
                 & (abs(tensor[..., 0, 2] - tensor[..., 2, 0]) <= 1.e-12)
                 & (abs(tensor[..., 1, 2] - tensor[..., 2, 1]) <= 1.e-12))
        # The full antisymmetric difference also rejects NaN/Inf diagonals.
        diagonal = np.isfinite(tensor.diagonal(axis1=-2, axis2=-1))
        if not diagonal.all():
            valid &= diagonal.all(axis=-1)
        return _points(valid)
    return _points(abs(tensor - tensor.swapaxes(-1, -2)) <= 1.e-12)


class _Plan:
    def __init__(self, xp, eye, count, record, modulus, layout, evaluate, *,
                 envelope=None, energy=None):
        self._xp, self._eye, self._count = xp, eye, count
        self._layout, self._evaluate = layout, evaluate
        self.kinematics = "small_strain" if envelope is None else "finite_strain"
        self.tangent_envelope, self._energy = envelope, energy
        self.history_bytes = 8 * sum(int(np.prod(shape)) for _, shape in layout)
        self.state_names = tuple(name for name, _ in layout)
        self.modulus_bound = float(modulus)
        if not isfinite(self.modulus_bound) or self.modulus_bound <= 0.:
            raise ValueError("A finite positive elastic modulus bound is required.")
        data = dict(schema="resident-material.v1", count=count, law=record, layout=layout)
        if envelope is not None:
            data["envelope"] = envelope.summary()
        encoded = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"),
                             default=float).encode()
        self.identity = sha256(encoded).hexdigest()

    def initial_state(self):
        """Fresh disjoint fields, all on the device selected by upload."""
        zeros = np.zeros if self._xp is np else self._eye.new_zeros
        return tuple(zeros(shape) for _, shape in self._layout)

    def _check_array(self, value, shape):
        xp = self._xp
        if (not isinstance(value, np.ndarray if xp is np else xp.Tensor)
                or value.shape != shape or value.dtype != xp.float64
                or (xp is not np and value.device != self._eye.device)):
            raise ValueError(f"Expected resident float64 array of shape {shape}.")

    def _check_fields(self, strain, history):
        self._check_array(strain, (self._count, 3, 3))
        if not isinstance(history, tuple) or len(history) != len(self._layout):
            raise ValueError("History does not match the bound material layout.")
        for value, (_, shape) in zip(history, self._layout, strict=True):
            self._check_array(value, shape)

    def energy(self, gradient, history):
        """Recoverable energy density per reference volume at a finite-strain state."""
        if self._energy is None:
            raise ValueError("Reference energy requires a finite-strain material.")
        self._check_fields(gradient, history)
        return self._energy(gradient, history)

    def polar(self, gradient):
        """Return R, U and a batch flag for F = R U in the declared stretch domain."""
        if self.tangent_envelope is None:
            raise ValueError("Polar decomposition requires a finite-strain material.")
        from ._resident_finite import polar
        self._check_array(gradient, (self._count, 3, 3))
        return polar(self._xp, self._eye, gradient)

    def update(self, strain, history, dt):
        """Return stress, candidate history and one device validity flag.

        Only fixed metadata and the procedure's scalar time step are checked
        on the host. The procedure must discard the entire trial on failure.
        """
        stress, candidate, valid, _ = self._trial(strain, history, dt, None, aggregate=True)
        return stress, candidate, valid.all()

    def update_points(self, strain, history, dt):
        """Return the same trial with a device bool per point, in original order."""
        stress, candidate, valid, _ = self._trial(strain, history, dt, None)
        return stress, candidate, valid

    def tangent_action(self, strain, history, dt, direction):
        """Apply the trial derivative with accepted history fixed. Return action and point mask."""
        self._check_array(direction, (self._count, 3, 3))
        _, _, valid, action = self._trial(strain, history, dt, direction)
        return action, valid

    def _trial(self, strain, history, dt, direction, aggregate=False):
        if (not isinstance(dt, (int, float, np.integer, np.floating))
                or isinstance(dt, bool) or not isfinite(dt) or dt <= 0.):
            raise ValueError("Expected a finite positive material time increment.")
        self._check_fields(strain, history)
        stress, candidate, valid, action = self._evaluate(strain, history, float(dt), direction)
        finite = self._xp.isfinite(stress)
        ok = (finite.all() if aggregate else _points(finite)) & valid
        if self.kinematics == "small_strain":
            ok = ok & _symmetric(strain)
        if direction is not None:
            ok = ok & _points(self._xp.isfinite(action))
            if self.kinematics == "small_strain":
                ok = ok & _symmetric(direction)
        return stress, candidate, ok, action


def _plastic(law, xp, eye, upload, count):
    table = j2._hardening_data(law)
    if table is not None:
        table = tuple(map(upload, table))
    # Reuse the existing compact J2 factors. No dense 9 x 9 tangents.
    basis = (eye, None, None, upload(j2._PAIRS))
    components = upload(j2._COMPONENT)

    def trial(strain, history, dt, direction):
        old, p = history
        # A negative PEEQ can make a hydrostatic point appear active and
        # divide by zero. Mask before the return, still reject the whole trial.
        nonnegative = p >= 0.
        factors, action = None, None
        if direction is not None:
            factors = xp.empty_like(strain).reshape(count, 9)[:, :8]
        stress, _, plastic, peeq, _ = j2._radial_return(
            xp, basis, law, strain, old, xp.where(nonnegative, p, 0.),
            table=table, stress_only=direction is None,
            factored=direction is not None, tangent_out=factors)
        if direction is not None:
            normal = factors[:, components].reshape(count, 3, 3)
            volume = _trace(direction)[:, None, None] * eye
            projected = (normal * direction).sum(axis=(1, 2))
            action = (law.bulk_modulus * volume
                      + factors[:, 6, None, None] * (direction - volume/3.)
                      - (factors[:, 7] * projected)[:, None, None] * normal)
        ok = (_symmetric(old) & (abs(_trace(old)) <= 1.e-10) & nonnegative
              & _symmetric(plastic) & (abs(_trace(plastic)) <= 1.e-10)
              & (peeq >= p) & xp.isfinite(peeq))
        return stress, (plastic, peeq), ok, action

    modulus = max(3 * law.bulk_modulus, 2 * law.shear_modulus)
    layout = (("plastic", (count, 3, 3)), ("peeq", (count,)))
    return _Plan(xp, eye, count, law.as_dict(), modulus, layout, trial)


def _elastic(law, xp, eye, count):
    lame, twice_mu = float(law.lambda_), 2 * float(law.mu)

    def apply(value):
        return lame * _trace(value)[:, None, None] * eye + twice_mu * value

    def trial(strain, history, dt, direction):
        return apply(strain), (), True, None if direction is None else apply(direction)

    return _Plan(xp, eye, count, law.as_dict(), max(3 * lame + twice_mu, twice_mu), (), trial)


def _maxwell_factors(xp, x):
    """Exact ramp update and nonnegative integral of squared overstress.

    With x = dt/tau, branch modulus M and strain change d, integrate
    q(z) = exp(-z) q0 + (1-exp(-z)) M d/x for 0 <= z <= x. Completing
    the square gives integral(q^2)/M = b (q0 + t M d)^2/M + c M d^2.
    The Taylor limit avoids subtracting near-equals for fast time steps.
    """
    decay = xp.exp(-x)
    loss = -xp.expm1(-x)
    safe = xp.where(x > 0., x, 1.)
    ramp = xp.where(x > 0., loss / safe, 1.)
    b = .5 * loss * (1. + decay)
    t = ramp / (1. + decay)  # tanh(x/2) / x
    z = xp.where(x < .05, x, 0.)
    z2 = z * z
    series = z * (1/12 + z2 * (-1/120 + z2 * (17/20160 - z2 * (31/362880))))
    c = xp.where(x < .05, series, (1. - 2. * t) / safe)
    return decay, ramp, b, t, c


def _branch_weights(xp, factors, modulus, shape):
    decay, ramp, b, t, c = (v.reshape(shape) for v in factors)
    m = modulus.reshape(shape)
    active = m > 0.
    return decay, m * ramp, b, t * m, c * m, active, xp.where(active, m, 1.)


def _overstress(xp, weights, old, increment):
    # Both scalar bulk and full tensor shear modes use the same ODE.
    decay, ramp, b, shift, loss, active, divisor = weights
    d = increment[:, None]
    new = decay * old + ramp * d
    shifted = old + shift * d
    dissipation = b * (shifted / divisor) * shifted + loss * d**2
    valid = _points(active | (old == 0.)) & _points(xp.isfinite(new))
    return new, dissipation.reshape(len(old), -1).sum(axis=1), valid


def _maxwell(law, xp, eye, upload, count):
    if law.shift is not None:
        raise ValueError("A shifted Maxwell law requires a temperature history.")
    # Dataclass freezing does not freeze the NumPy spectra. Revalidate and
    # copy once so the resident coefficients and checkpoint identity agree.
    law = replace(law)
    shear = upload(2. * law.shear_branch_moduli)
    bulk, times = upload(law.bulk_branch_moduli), upload(law.relaxation_times)

    def weights(dt):
        factors = _maxwell_factors(xp, dt / times)
        return (_branch_weights(xp, factors, shear, (-1, 1, 1)),
                _branch_weights(xp, factors, bulk, (-1,)))

    # Only spectrum and dt enter these coefficients. A different step can
    # evict them, so never capture an evictable tensor's address in a graph.
    cached_weights = lru_cache(maxsize=1)(weights)

    def trial(strain, history, dt, direction):
        old, shear_old, bulk_old, energy = history
        selected = .5 * (strain + strain.swapaxes(1, 2))
        tr, previous = _trace(selected), _trace(old)
        dev = selected - tr[:, None, None] * eye / 3.
        old_dev = old - previous[:, None, None] * eye / 3.
        capturing = xp is not np and times.is_cuda and xp.cuda.is_current_stream_capturing()
        sw, pw = weights(dt) if capturing else cached_weights(dt)
        s, ds, valid_s = _overstress(xp, sw, shear_old, dev - old_dev)
        p, dp, valid_p = _overstress(xp, pw, bulk_old, tr - previous)
        stress = (law.equilibrium_bulk_modulus * tr[:, None, None] * eye
                  + 2. * law.equilibrium_shear_modulus * dev
                  + s.sum(axis=1) + p.sum(axis=1)[:, None, None] * eye)
        accumulated = energy + (ds + dp)
        ok = (valid_s & valid_p & _symmetric(old) & _symmetric(shear_old)
              & _points(abs(_trace(shear_old)) <= 1.e-10 * shear)
              & (energy >= 0.) & (accumulated >= energy)
              & xp.isfinite(accumulated))
        action = None
        if direction is not None:
            volume = _trace(direction)[:, None, None] * eye
            action = ((law.equilibrium_bulk_modulus + pw[1].sum()) * volume
                      + (2.*law.equilibrium_shear_modulus + sw[1].sum())
                      * (direction - volume/3.))
        return stress, (selected, s, p, accumulated), ok, action

    modulus = max(3 * law.instantaneous_bulk_modulus, 2 * law.instantaneous_shear_modulus)
    layout = tuple((v.name, (count, *v.shape)) for v in law.state_schema.variables)
    return _Plan(xp, eye, count, law.as_dict(), modulus, layout, trial)


def _single(law, xp, eye, upload, count):
    if j2.supports_batch(law):
        return _plastic(law, xp, eye, upload, count)

    from ..materials.properties import ElasticIsotropicProperties
    if type(law) is ElasticIsotropicProperties:
        return _elastic(law, xp, eye, count)

    from .viscoelasticity import IsotropicGeneralizedMaxwell
    if type(law) is IsotropicGeneralizedMaxwell:
        return _maxwell(law, xp, eye, upload, count)
    from .fiber_damage import FiberDamageProperties, MatrixDamageProperties
    from .hyperelasticity import NeoHookeanProperties
    if type(law) in (NeoHookeanProperties, FiberDamageProperties, MatrixDamageProperties):
        from ._resident_finite import finite_material
        return finite_material(law, xp, eye, upload, count)
    raise TypeError("Resident material requires 3D isotropic elasticity, linear or tabulated "
                    "isotropic J2, unshifted isotropic generalized Maxwell, "
                    "compressible Neo-Hookean, isotropic matrix or tensile fiber damage.")


def _partition(regions, count):
    parts = []
    for region in regions:
        if not isinstance(region, tuple) or len(region) != 2:
            raise ValueError("Each material region must be a (law, point_indices) pair.")
        law, indices = region
        if isinstance(indices, (list, tuple)) and any(
                isinstance(i, (bool, np.bool_)) for i in indices):
            raise ValueError("Boolean flags cannot be used as point indices.")
        ids = np.asarray(indices)
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= count):
            raise ValueError("Each region needs a nonempty vector of valid integer point indices.")
        parts.append((law, ids.astype(np.int64)))
    if (sum(len(ids) for _, ids in parts) != count
            or not (np.bincount(np.concatenate([ids for _, ids in parts])) == 1).all()):
        raise ValueError("Material regions must partition all points exactly once.")
    return parts


def bind_material(law, xp, upload, count):
    """Bind one law or a tuple of disjoint (law, point_indices) regions.

    Regional fields are compact, in the declared point order. Region order
    and local ordering both enter the restart identity. Regions must share
    kinematics. The modulus bounds local stiffness within the law's domain.
    """
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count <= 0:
        raise ValueError("Expected a positive integer material point count.")
    count = int(count)
    eye = upload(np.eye(3))
    if not isinstance(law, tuple):
        return _single(law, xp, eye, upload, count)

    regions, record, layout = [], [], []
    for index, (material, ids) in enumerate(_partition(law, count)):
        plan = _single(material, xp, eye, upload, len(ids))
        if regions and plan.kinematics != regions[0][1].kinematics:
            raise ValueError("All resident regions must share the same kinematics.")
        record.append((plan.identity, sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest()))
        selection = slice(len(layout), len(layout) + len(plan.state_names))
        # A contiguous region can read and write directly into its own
        # rows. Preserve the caller's point order for all other partitions.
        contiguous = ids[-1] - ids[0] == len(ids) - 1 and np.all(np.diff(ids) == 1)
        rows = slice(int(ids[0]), int(ids[-1]) + 1) if contiguous else upload(ids)
        regions.append((rows, plan, selection))
        layout.extend((f"R{index}_{name}", shape) for name, shape in plan._layout)

    def trial(strain, history, dt, direction):
        stress = xp.empty_like(strain)
        action = None if direction is None else xp.empty_like(strain)
        candidates, valid = [], xp.ones_like(strain[:, 0, 0], dtype=bool if xp is np else xp.bool)
        for ids, plan, selection in regions:
            local, updated, ok, tangent = plan._evaluate(
                strain[ids], history[selection], dt, None if direction is None else direction[ids])
            stress[ids] = local
            candidates.extend(updated)
            if ok is not True:
                valid[ids] = ok
            if action is not None:
                action[ids] = tangent
        return stress, tuple(candidates), valid, action

    def energy(gradient, history):
        values = xp.empty_like(gradient[:, 0, 0])
        for ids, plan, selection in regions:
            values[ids] = plan._energy(gradient[ids], history[selection])
        return values

    largest = max((plan for _, plan, _ in regions), key=lambda p: p.modulus_bound)
    return _Plan(xp, eye, count, record, largest.modulus_bound, tuple(layout), trial,
                 envelope=largest.tangent_envelope,
                 energy=energy if largest.kinematics == "finite_strain" else None)
