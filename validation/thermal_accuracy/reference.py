# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Continuum references, deliberately independent of AgentFEM."""

import numpy as np
from scipy.optimize import brentq


def rod(t, x=0.08, omega=np.pi / 40, modes=128):
    L = 0.1
    kappa = 35 / (7200 * 440.5)
    q = np.sqrt(1j * omega / kappa)
    response = np.sinh(q * x) / np.sinh(q * L)
    t = np.atleast_1d(t)
    n = np.arange(1, modes + 1)
    lam = kappa * (np.pi * n / L) ** 2
    coeff = (
        2
        * (-1.0) ** (n + 1)
        / (n * np.pi)
        * lam
        / (lam + 1j * omega)
        * np.sin(n * np.pi * x / L)
    )
    y = np.imag(response * np.exp(1j * omega * t) - np.exp(-np.outer(t, lam)) @ coeff)
    return 100 * np.where(t == 0.0, 0.0, y)


def rect(x=0.6, y=0.2, modes=96, h=750.0):
    a, b = 0.6, 1.0
    beta = h / 52.0

    def root(z):
        return z * np.tan(z) - a * beta

    z = np.array(
        [
            brentq(root, j * np.pi, (j + 0.5) * np.pi - 1e-8, xtol=1e-14)
            for j in range(modes)
        ]
    )
    k = z / a
    refl = (k - beta) / (k + beta)
    c = 4 * np.sin(z) / (2 * z + np.sin(2 * z))
    return 100 * np.sum(
        c
        * np.cos(k * x)
        * (np.exp(-k * y) + refl * np.exp(-k * (2 * b - y)))
        / (1 + refl * np.exp(-2 * k * b))
    )


def bar(n, *, lump=False):
    """Unit-area Q1 bar, implicit Euler with one-second steps."""
    dx = 0.1 / n
    C = np.zeros((n + 1, n + 1))
    K = np.zeros_like(C)
    for i in range(n):
        C[i : i + 2, i : i + 2] += 7200 * 440.5 * dx / 6 * np.array([[2, 1], [1, 2]])
        K[i : i + 2, i : i + 2] += 35 / dx * np.array([[1, -1], [-1, 1]])
    if lump:
        C = np.diag(C.sum(axis=1))
    z = np.zeros(n + 1)
    mat = C + K
    series = [0.0]
    for t in range(1, 33):
        rhs = C @ z
        z[-1] = 100 * np.sin(0.07854 * t)
        z[1:-1] = np.linalg.solve(mat[1:-1, 1:-1], rhs[1:-1] - mat[1:-1, -1] * z[-1])
        series.append(z[4 * n // 5])
    return np.array(series)
