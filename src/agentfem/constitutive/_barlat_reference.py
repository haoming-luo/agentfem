# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable plane-stress return, using the inverse elastic metric relation."""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from ._barlat_lian import _normal


def _jacobian(fn, x):
    # Real analytic extension away from yield switches and hardening knots.
    return np.column_stack([fn(x + 1.0e-24j * d).imag / 1.0e-24 for d in np.eye(len(x))])


def plane_return(material, t, old):
    """One implicit endpoint. Solve C=Fp.T exp(2*elastic_log_strain) Fp."""
    base = old[:9].reshape(3, 3)
    if (
        old[9] < 0
        or base[2, 2] <= 0
        or np.any(old[[2, 5, 6, 7]] != 0)
        or abs(np.linalg.det(base) - 1.0) >= 1.0e-8
    ):
        raise ValueError("Expected isochoric, aligned sheet history and nonnegative PEEQ.")
    if np.linalg.det(t.T @ t) <= 1.0e-10:
        raise ValueError("Degenerate sheet tangent columns.")
    base = base[:2, :2]
    E, nu = material.young, material.poisson
    ep, sy = material._ep, material._sy
    coeff = material._coefficients

    def strength(p):
        k = np.searchsorted(ep, p.real, side="right")
        if k == len(ep):
            return sy[-1] / E
        return (sy[k - 1] + (p - ep[k - 1]) * (sy[k] - sy[k - 1]) / (ep[k] - ep[k - 1])) / E

    fe = t @ np.linalg.inv(base)
    w, v = np.linalg.eigh(fe.T @ fe)
    loge = (v * (0.5 * np.log(w))) @ v.T
    M = (loge + nu / (1 - nu) * np.trace(loge) * np.eye(2)) / (1 + nu)
    trial = M[[0, 1, 0], [0, 1, 1]]
    q = _normal(trial, *coeff)[0]
    y = strength(old[9])
    plastic = q > y + max(y * 1.0e-12, 16 * np.finfo(float).eps)

    def evaluate(x, flat):
        T = flat.reshape(3, 2)
        u, v, tau = x[:3]
        M = np.array([[u, tau], [tau, v]])
        fp = base
        if plastic:
            q, (nx, ny, nt) = _normal(x[:3], *coeff)
            fp = expm(x[3] * np.array([[nx, nt], [nt, ny]])) @ base
        elastic = (1 + nu) * M - nu * (u + v) * np.eye(2)
        metric = fp.T @ expm(2 * elastic) @ fp - T.T @ T
        r = metric[[0, 1, 0], [0, 1, 1]] / 2
        if plastic:
            r = np.append(r, q - strength(old[9] + x[3]))
        # P = Fe Ce^-1 M Fp^-T. Use the imposed columns to compute Fe.
        F = T @ np.linalg.inv(fp)
        P = E * F @ np.linalg.solve(F.T @ F, M) @ np.linalg.inv(fp.T)
        return np.concatenate((r, P.ravel(), fp.ravel()))

    flat = t.ravel()
    x = trial
    if plastic:
        # Normalize distance to yield. A bound at dp=0 otherwise nudges
        # the initial guess far outside a near-elastic increment.
        start = np.r_[trial * (y / q), 0.0]
        scale = q - y

        def residual(z):
            return evaluate(start + scale * z, flat)[:4] / scale

        solved = least_squares(
            residual,
            np.zeros(4),
            jac=lambda z: _jacobian(residual, z),
            x_scale="jac",
            bounds=([-np.inf] * 3 + [0.0], np.inf),
            max_nfev=200,
            ftol=None,
            xtol=1.0e-14,
            gtol=1.0e-14,
        )
        x = start + scale * solved.x
    n = len(x)
    values = evaluate(x, flat)
    if (
        not np.isfinite(values).all()
        or np.max(abs(values[:n])) > 2.0e-13
        or (plastic and x[3] <= 0)
    ):
        raise RuntimeError("Barlat-Lian plane stress did not converge. Reduce the increment.")
    dx = _jacobian(lambda z: evaluate(z, flat), x)
    dt = _jacobian(lambda z: evaluate(x, z), flat)
    tangent = (dt - dx @ np.linalg.solve(dx[:n], dt[:n]))[n : n + 6]
    fp = np.eye(3)
    fp[:2, :2] = values[-4:].reshape(2, 2)
    fp[2, 2] = 1.0 / np.linalg.det(fp[:2, :2])
    height = fp[2, 2] * np.exp(-nu * (x[0] + x[1]))
    out = np.r_[
        values[n : n + 6],
        tangent.ravel(),
        fp.ravel(),
        old[9] + (x[3] if plastic else 0.0),
        height / np.linalg.norm(np.cross(t[:, 0], t[:, 1])),
    ]
    if not np.isfinite(out).all() or out[52] <= 0:
        raise RuntimeError("Invalid Barlat-Lian sheet response.")
    return out
