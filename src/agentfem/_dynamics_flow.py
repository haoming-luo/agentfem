# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Convective transverse inertia of a straight, slender beam in axial flow."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AxialFlowSpectrum:
    """Frequencies in Hz, sorted by real part independently at each speed."""

    speeds: np.ndarray
    frequencies: np.ndarray
    rest: object
    displacement: np.ndarray

    def divergence_bracket(self, *, growth_floor=1.0e-10, frequency_tolerance=1.0e-5):
        """First sampled nonoscillatory growth for exp(i 2 pi f t), not flutter."""
        if (
            not np.isfinite([growth_floor, frequency_tolerance]).all()
            or growth_floor < 0
            or frequency_tolerance <= 0
        ):
            raise ValueError("Use nonnegative growth floor and positive frequency tolerance (Hz).")
        f = self.frequencies
        hits = np.flatnonzero(
            ((f.imag < -growth_floor) & (np.abs(f.real) < frequency_tolerance)).any(axis=1)
        )
        if not hits.size or hits[0] == 0:
            raise ValueError("No bracketed divergence on this speed grid.")
        return self.speeds[hits[0] - 1 : hits[0] + 1].copy()


def _project_transport(x, u, slope):
    """Project integral N^T dN/dx and N^T d²N/dx² with exact cubic quadrature."""
    h = np.diff(x)[:, None, None]
    C = np.zeros((u.shape[-1], u.shape[-1]))
    K = np.zeros_like(C)
    # q(s) = u0 + b*s + c*s² + d*s³ on each interval, s in [0,1].
    b = h * slope[:-1]
    c = 3 * np.diff(u, axis=0) - 2 * b - h * slope[1:]
    d = -2 * np.diff(u, axis=0) + b + h * slope[1:]
    for s, w in zip(*np.polynomial.legendre.leggauss(3)):
        s = 0.5 * (s + 1.0)
        q = u[:-1] + s * (b + s * (c + s * d))
        test = q.reshape(-1, q.shape[-1]).T * (w / 2)
        C += test @ (b + s * (2 * c + 3 * s * d)).reshape(-1, q.shape[-1])
        K += test @ ((2 * c + 6 * s * d) / h).reshape(-1, q.shape[-1])
    return C, K


def axial_flow_spectrum(step, *, speeds, added_mass, max_free_dofs=2048):
    """Scan convected fluid inertia in transverse Hermite modes of a stationary beam.

    Include fluid added mass per length in the input modal mass exactly once.
    Positive speeds follow the beam frame's first axis. A single straight
    serial line, uniform added mass and pure bending modes are required.
    """
    from ._modal_search import _dense_step
    from .dynamics import solve_dense_modes

    speeds = np.asarray(speeds, dtype=float)
    if (
        speeds.ndim != 1
        or len(speeds) < 2
        or not np.isfinite(speeds).all()
        or (np.diff(speeds) <= 0).any()
        or speeds[0] < 0
        or not np.isfinite(added_mass)
        or added_mass <= 0
    ):
        raise ValueError("Use increasing nonnegative speeds and positive added mass per length.")
    beam, inertia = step.stiffness, step.mass
    if (
        beam.kind != "euler_bernoulli_beam"
        or inertia.kind != "euler_bernoulli_mass"
        or beam.operation != "primitive"
        or inertia.operation != "primitive"
        or not np.allclose(beam.metadata["frame"], inertia.metadata["frame"])
        or added_mass > inertia.metadata["line_density"]
    ):
        raise ValueError("Use matching Hermite stiffness and mass including the added mass.")
    V, free, k, m = _dense_step(step, max_free_dofs)
    tangent = np.asarray(beam.metadata["frame"])[0]
    xyz = V.tabulate_dof_coordinates()
    x = xyz @ tangent
    nodes = x.argsort()
    cells = V.dofmap.list
    spans = np.sort(nodes.argsort()[cells], axis=1)
    if (
        len(cells) != len(x) - 1
        or np.any(np.diff(x[nodes]) <= 0)
        or np.any(np.diff(spans, axis=1) != 1)
        or np.unique(spans[:, 0]).size != len(cells)
        or not np.allclose(xyz - xyz[0], np.outer(x - x[0], tangent), atol=1.0e-12)
    ):
        raise ValueError("Use one connected straight beam parallel to the frame axis.")
    # A rigid mode omitted by the positive-frequency filter can itself be unstable.
    try:
        np.linalg.cholesky(k)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Support the beam against rigid motion before the speed scan.") from exc
    rest = solve_dense_modes(k, m, modes=step.modes)
    if not rest.metadata["selected_clusters_complete"]:
        raise ValueError("Do not truncate a repeated bending frequency.")
    phi = np.zeros((6 * len(x), rest.mode_count))
    phi[free] = rest.modes
    vectors = phi.reshape(len(x), 6, -1)
    u, rotation = vectors[:, :3], vectors[:, 3:]
    if any(
        not np.allclose(np.einsum("ijk,j->ik", component, tangent), 0.0, atol=1.0e-9)
        for component in (u, rotation)
    ):
        raise ValueError("Constrain axial and torsional modes before projecting axial flow.")
    slopes = np.cross(rotation, tangent, axisa=1, axisc=1)
    C, K = _project_transport(x[nodes], u[nodes], slopes[nodes])
    M = rest.modes.T @ m @ rest.modes
    Ks = rest.modes.T @ k @ rest.modes
    n = rest.mode_count
    top = np.hstack([np.zeros((n, n)), np.eye(n)])
    frequencies = []
    for speed in speeds:
        bottom = np.hstack([Ks + added_mass * speed**2 * K, 2 * added_mass * speed * C])
        generator = np.vstack([top, -np.linalg.solve(M, bottom)])
        frequencies.append(np.linalg.eigvals(generator) / (2j * np.pi))
    return AxialFlowSpectrum(speeds.copy(), np.sort(frequencies, axis=1), rest, u.copy())
