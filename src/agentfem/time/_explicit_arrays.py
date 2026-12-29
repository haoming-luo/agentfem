# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Array kernels shared by the central difference fallback and device checks."""


def predict(x, v, a, dt):
    return x + dt * v + 0.5 * dt**2 * a


def half_step(v, a, dt):
    return v + 0.5 * dt * a


def acceleration(residual, inverse_mass):
    return -residual * inverse_mass


def predict_into(xp, out, x, v, a, dt, *, scratch=None):
    """Disjoint FP64 buffers, including optional preallocated acceleration term."""
    coefficient = 0.5 * dt**2
    correction = coefficient * a if scratch is None else xp.multiply(a, coefficient, out=scratch)
    xp.multiply(v, dt, out=out)
    xp.add(x, out, out=out)
    xp.add(out, correction, out=out)


def half_step_into(xp, out, v, a, dt):
    """As above, out must not alias the inputs."""
    xp.multiply(a, 0.5 * dt, out=out)
    xp.add(v, out, out=out)


def acceleration_into(xp, out, residual, inverse_mass):
    """Use the owned acceleration buffer as scratch for the signed residual."""
    xp.negative(residual, out=out)
    xp.multiply(out, inverse_mass, out=out)
