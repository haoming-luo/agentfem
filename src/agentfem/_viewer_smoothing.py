# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in display averaging. Never modify source arrays or merge interfaces."""
import numpy as np


def region_choices(grid):
    return [name for name, values in grid.cell_data.items()
            if np.asarray(values).shape == (grid.n_cells,)
            and np.asarray(values).dtype.kind in 'iu'
            and np.unique(values).size <= 256]


def average_cell_colors(grid, values, region=None, method='average'):
    """Average the selected scalar at shared nodes, separately per region.

    No node welding, geometric smoothing, tensor recovery or time interpolation.
    Without a region array the user explicitly treats the mesh as one domain.
    The range remains the caller's original cell range, not the averaged range.
    """
    import pyvista as pv
    if method not in {'average', 'preserve_jumps', 'edge_aware'}:
        raise ValueError('Choose Average color smoothing.')
    # Old saved views remain readable; all display paths use native averaging.
    # Retired experimental methods duplicated topology and slowed interaction.
    values = np.asarray(values, dtype=float)
    if values.shape != (grid.n_cells,) or not np.isfinite(values).all():
        raise ValueError('Cell color averaging needs one finite scalar per cell.')
    if region and region not in region_choices(grid):
        raise ValueError('Choose an integer cell-region field with at most 256 regions.')
    # Discard the unused field buffers before copying the geometry. The
    # returned grid must still own geometry independent of the source.
    structure = grid.NewInstance()
    structure.CopyStructure(grid)
    structure.GetFieldData().ShallowCopy(grid.GetFieldData())
    detached = type(grid)()
    detached.DeepCopy(structure)
    key = '__averaged_cell_color__'
    detached.cell_data.set_array(values, key, deep_copy=True)
    if region:
        labels = np.asarray(grid.cell_data[region])
        parts = [detached.extract_cells(np.flatnonzero(labels == label)).cell_data_to_point_data(
            pass_cell_data=True) for label in np.unique(labels)]
        result = pv.MultiBlock(parts).combine(merge_points=False) if len(parts) > 1 else parts[0]
    else:
        result = detached.cell_data_to_point_data(pass_cell_data=True)
    return result, np.asarray(result.point_data[key]).copy()
