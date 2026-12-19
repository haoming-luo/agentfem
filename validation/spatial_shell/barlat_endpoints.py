# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the finite-strain stress test through the public sheet interface."""

import json
import numpy as np

from agentfem.constitutive import BarlatLianPlasticity


def verify(m, ratios):
    rng = np.random.default_rng(203)
    ep = np.r_[0.0, np.geomspace(0.0001, 1.0, 110)]
    sy = 565.32 * (0.007117 + ep) ** 0.2589
    law = BarlatLianPlasticity(
        young=206000.0,
        poisson=0.3,
        plastic_strain=ep,
        yield_stress=sy,
        r0=ratios[0],
        r45=ratios[1],
        r90=ratios[2],
        exponent=m,
    )
    # Synthetic, independent endpoints. Same history, E, table, and random draws
    # for each set of ratios. These are not observations on four steel grades.
    f = np.eye(3)[None] + rng.normal(0.0, 0.06, (2000, 3, 3))
    trial = [law.plane_stress(t[:, :2]) for t in f]
    state = np.stack([v.state_new for v in trial])
    nominal = np.stack([v.first_piola for v in trial])
    F = np.stack([v.deformation_gradient for v in trial])
    A = np.stack([v.tangent for v in trial])
    if not all(np.isfinite(v).all() for v in (F, nominal, state, A)):
        raise ValueError("Non-finite output")
    fp = state[:, :9].reshape(-1, 3, 3)
    dp = state[:, 9]
    fe = F @ np.linalg.inv(fp)
    # Rebuild the Mandel stress and measure q independently by diagonalizing
    # the transformed 2x2 tensor. No polynomial or Newton residual is reused.
    M = fe.transpose(0, 2, 1) @ nominal @ fp.transpose(0, 2, 1)
    data = law.as_dict()
    a, h, p = (data[k] for k in ("a", "h", "p"))
    S = M[:, :2, :2] * np.array([[1.0, p], [p, h]])
    u, v = np.linalg.eigvalsh(S).T
    q = (0.5 * (a * (u**m + v**m) + (2 - a) * (u - v) ** m)) ** (1 / m)
    yield_stress = np.interp(dp, ep, sy)
    residual = (q - yield_stress) / yield_stress
    err = np.where(dp > 0.0, abs(residual), np.maximum(residual, 0.0))
    volume = np.abs(np.linalg.det(fp) - 1.0)
    if (
        err.max() > 1.0e-8
        or volume.max() > 1.0e-12
        or np.min(dp) < 0.0
        or np.min(np.linalg.det(F)) <= 0
        or np.any(nominal[:, :, 2])
    ):
        raise ValueError("Sheet return violated admissibility, yield or plastic volume")
    return dict(
        exponent=m,
        ratios=ratios,
        trials=len(f),
        plastic=int(np.count_nonzero(dp > 0)),
        max_dp=float(dp.max()),
        max_relative_yield_error=float(err.max()),
        max_volume_error=float(volume.max()),
    )


def load_path(m, ratios):
    """Bend the loading path in strain space. Compare at the same endpoint."""
    law = BarlatLianPlasticity(
        young=200000.0,
        poisson=0.3,
        r0=ratios[0],
        r45=ratios[1],
        r90=ratios[2],
        exponent=m,
        plastic_strain=(0.0, 1.0),
        yield_stress=(160.0, 760.0),
    )
    nominal = {}
    for n in (1, 4, 16, 64, 256, 1024):
        state = None
        for a in np.arange(1, n + 1) / n:
            t = np.array(
                [[1.0 + 0.1 * a, 0.12 * a * a], [0.0, 1.0 - 0.03 * a], [0.0, 0.0]]
            )
            point = law.plane_stress(t, state_old=state)
            state = point.state_new
        nominal[n] = point.first_piola
    ref = nominal.pop(1024)
    errors = {
        n: float(np.linalg.norm(p - ref) / np.linalg.norm(ref))
        for n, p in nominal.items()
    }
    if not np.all(np.diff(list(errors.values())) < 0.0) or errors[256] > 1.0e-3:
        raise ValueError("Nonproportional path did not converge under subdivision")
    return dict(exponent=m, ratios=ratios, relative_P_difference_to_1024=errors)


if __name__ == "__main__":
    groups = [
        (6, (1.79, 1.51, 2.27)),
        (8, (0.65, 0.40, 0.77)),
        (6, (1.0, 1.0, 1.0)),
        (8, (0.2115, 1.5769, 0.6923)),
    ]
    report = dict(
        endpoints=[verify(m, r) for m, r in groups],
        load_paths=[load_path(m, r) for m, r in groups[:2]],
    )
    print(json.dumps(report, indent=2, allow_nan=False))
