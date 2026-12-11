# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Piecewise-linear display of a nodal tensor grid without dropping solver nodes."""

import numpy as np


def tensor_display_mesh(space):
    cell = space.mesh.topology.cell_type.name
    if cell not in {"quadrilateral", "hexahedron"}:
        return None
    element = space.element.basix_element
    if element.degree <= 2:
        return None
    if element.family.name != "P" or not element.interpolation_is_identity or element.discontinuous:
        return None
    points = element.points
    width, dim = element.degree + 1, points.shape[1]
    if len(points) != width**dim:
        return None
    # Basix enumerates by entity, not raster order. The DOF map includes the
    # orientation of each cell. Group nearly equal reference abscissas only.
    addresses = []
    for axis in points.T:
        ordered = np.argsort(axis)
        groups = np.cumsum(np.r_[False, np.diff(axis[ordered]) > 1.e-12])
        if groups[-1] != width - 1:
            return None
        addresses.append(groups[np.argsort(ordered)])
    indices = np.ravel_multi_index(tuple(addresses), (width,) * dim)
    if np.unique(indices).size != len(points):
        return None
    grid = np.argsort(indices).reshape((width,) * dim)
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    if dim == 3:
        corners = [(*xy, z) for z in (0, 1) for xy in corners]
    subcells = np.stack([grid[tuple(slice(i, i + width - 1) for i in corner)]
                         for corner in corners], axis=-1).reshape(-1, len(corners))
    source = np.asarray(space.dofmap.list)
    connectivity = source[:, subcells].reshape(-1, len(corners))
    topology = np.empty((len(connectivity), len(corners) + 1), dtype=source.dtype)
    topology[:, 0], topology[:, 1:] = len(corners), connectivity
    mesh = (topology.ravel(), np.full(len(topology), 9 if dim == 2 else 12, dtype=np.uint8),
            space.tabulate_dof_coordinates())
    parents = np.repeat(np.arange(len(source)), len(subcells))
    return mesh, parents
