# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Display-only selection shared by the live and saved-view renderers."""
import math
import numpy as np

from ._viewer_smoothing import region_choices


def visibility(view):
    axis = view.get("clip_axis", "")
    region = view.get("part_field", "")
    hidden = view.get("hidden_parts", [])
    coordinate = view.get("clip_at", 0.)
    if (not isinstance(region, str) or not isinstance(hidden, list)
            or len(hidden) > 256 or (hidden and not region)
            or any(type(tag) is not int for tag in hidden)):
        raise ValueError("Choose integer part IDs and a cell region field.")
    if (axis not in ("", "x", "y", "z") or type(coordinate) not in (int, float)
            or not math.isfinite(coordinate)):
        raise ValueError("Choose a clipping axis and a finite coordinate.")
    return axis, coordinate, region, hidden


def visible_grid(grid, view):
    """Hide complete regions before cutting the displayed geometry at x/y/z <= value."""
    axis, coordinate, region, hidden = visibility(view)
    if hidden:
        if region not in region_choices(grid):
            raise ValueError("Part visibility requires a saved integer cell region field.")
        labels = np.asarray(grid.cell_data[region])
        if not set(hidden).issubset(np.unique(labels).tolist()):
            raise ValueError("Selected part IDs are absent in this frame.")
        keep = np.flatnonzero(~np.isin(labels, hidden))
        if not len(keep):
            raise ValueError("Keep at least one visible part.")
        grid = grid.extract_cells(keep)
    if axis:
        origin = np.zeros(3)
        origin["xyz".index(axis)] = coordinate
        grid = grid.clip(normal=axis, origin=origin, invert=True)
        if not grid.n_cells:
            raise ValueError("Clipping removed every cell. Adjust the plane.")
    return grid
