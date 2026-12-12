# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Measure one straight flange from ordered, unloaded x,z coordinates (CSV).

Select the same physical stations before comparing meshes. No target angle is
an input. Coordinates must be current positions, not displacements.
"""

import numpy as np

from ..results import profile_orientation as measure


def measure_draw_bend_edges(data):
    """Use preregistered material coordinates, not a window picked on the released shape."""
    result = {}
    for y in (0.,5.):
        edge = data[np.isclose(data["reference_y"],y,rtol=0,atol=1e-9)]
        edge = np.sort(edge,order="reference_x")
        for lo,hi in ((130.,165.),(135.,160.)):
            pick = edge[(edge["reference_x"] >= lo-1e-9) & (edge["reference_x"] <= hi+1e-9)]
            ref = pick["reference_x"]
            if (len(ref)<5 or not np.isclose(ref[0],lo) or not np.isclose(ref[-1],hi)
                    or np.any(np.diff(ref)<=0)):
                raise ValueError("Released edge does not span the frozen measurement window in material order.")
            result[f"edge_{y:g}_window_{lo:g}_{hi:g}"] = measure(np.column_stack((pick["x"],pick["z"])))
    return result
