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
    # A large offset along one axis must not hide a shift along another.
    scale = np.maximum(np.max(np.abs(parent), axis=1), np.finfo(float).tiny)
    tol = 64*np.finfo(float).eps*scale
    matches = np.all(np.abs(dst[:,:,None,:]-parent[:,None,:,:])
                     <= tol[:,None,None,:], axis=-1)
    if not (np.all(matches.sum(axis=1)==1) and np.all(matches.sum(axis=2)==1)):
        raise ValueError("Retained material points do not form a one-to-one match inside their parent cell.")
    n = src.shape[1]
    return (cells.astype(np.intp)[:,None]*n + matches.argmax(axis=2)).ravel()


def retained_shell_dofs(parent_space, child_space, cell_map):
    """Child-to-parent local scalar DOFs for the verified P2/CR vector pair.

    Field and parent-cell identity come first: translation and rotation can
    occupy the same coordinate. Shared child DOFs must agree in every cell.
    """
    def count(V):
        m = V.dofmap.index_map
        return (m.size_local+m.num_ghosts)*V.dofmap.index_map_bs
    result = np.full(count(child_space),-1,dtype=np.intp)
    for part in (0,1):
        src, si = parent_space.sub(part).collapse()
        dst, di = child_space.sub(part).collapse()
        bs = src.dofmap.bs
        if bs != 3 or dst.dofmap.bs != bs or src.ufl_element() != dst.ufl_element():
            raise ValueError("Incompatible shell displacement or rotation element.")
        s, d = np.asarray(src.dofmap.list), np.asarray(dst.dofmap.list)
        rows = np.arange(len(d),dtype=np.int32)
        ids = cell_map.sub_topology_to_topology(rows,False)
        idx = retained_point_indices(ids,src.tabulate_dof_coordinates()[s],
                                     dst.tabulate_dof_coordinates()[d])
        source = np.asarray(si).reshape(-1,bs)[s.ravel()[idx]].ravel()
        target = np.asarray(di).reshape(-1,bs)[d.ravel()].ravel()
        result[target] = source
        if not np.array_equal(result[target],source):
            raise ValueError("Adjacent cells disagree on a retained shell DOF.")
    if (result < 0).any():
        raise ValueError("Unmapped retained shell DOF.")
    return result
