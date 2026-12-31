# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Physical inputs shared by cell-centred conduction schemes."""

import numpy as np


def _real(data):
    values = np.asarray(data)
    if values.dtype.kind not in "uif" or not np.isfinite(values).all():
        raise ValueError("Expected finite real data.")
    return values.astype(float, copy=False)


def _tensor(conductivity, centers):
    size, dim = centers.shape
    k = _real(conductivity(centers) if callable(conductivity) else conductivity)
    if k.ndim <= 1:
        k = np.broadcast_to(k, (size,))[:, None, None] * np.eye(dim)
    if k.shape == (dim, dim):
        k = np.broadcast_to(k, (size, dim, dim))
    if k.shape != (size, dim, dim) or not np.array_equal(k, k.transpose(0, 2, 1)):
        raise ValueError("Expected a scalar or a symmetric conductivity tensor per cell.")
    if np.any(np.linalg.eigvalsh(k) <= 0):
        raise ValueError("Conductivity must be positive definite.")
    return k
