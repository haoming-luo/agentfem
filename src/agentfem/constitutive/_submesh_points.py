# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact gather indices for unchanged material points of retained cells."""
import numpy as np


def retained_point_indices(parent_cells, source_xyz, target_xyz):
    """Match only inside each declared parent; never interpolate material history.

    Coordinates are in the same reference chart. The caller owns the parent
    topology map and checks material frames, layers and integration rules.
    Arrays are local (visible cells, points per cell, coordinate components).
    """
    cells = np.asarray(parent_cells)
    src, dst = (np.asarray(a, dtype=float) for a in (source_xyz, target_xyz))
    if (cells.ndim != 1 or cells.dtype.kind not in "iu" or src.ndim != 3
            or dst.shape != (cells.size, *src.shape[1:]) or min(src.shape[1:]) < 1
            or np.any(cells >= len(src)) or np.any(cells < 0)
            or np.unique(cells).size != cells.size):
        raise ValueError("Expected distinct retained parent cells with matching point layouts.")
    parent = src[cells]
    if not np.isfinite(parent).all() or not np.isfinite(dst).all():
        raise ValueError("Material point coordinates must be finite.")
    scale = np.maximum(np.max(np.abs(parent), axis=(1,2)), np.finfo(float).tiny)
    tol = 64*np.finfo(float).eps*scale
    matches = (np.max(np.abs(dst[:,:,None,:]-parent[:,None,:,:]),axis=-1)
               <= tol[:,None,None])
    if not (np.all(matches.sum(axis=1)==1) and np.all(matches.sum(axis=2)==1)):
        raise ValueError("Retained material points do not form a one-to-one match inside their parent cell.")
    n = src.shape[1]
    return (cells.astype(np.intp)[:,None]*n + matches.argmax(axis=2)).ravel()
