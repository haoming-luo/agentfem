# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Display an axis-aligned reflection of serial, planar P1 results."""

from numbers import Integral, Real

import numpy as np
from dolfinx import fem
from mpi4py import MPI

from .. import mesh, spaces
from .cell_data import _CellFieldTransport


def _real(values, shape, label):
    array = np.asarray(values)
    if np.ma.isMaskedArray(values) or array.shape != shape or array.dtype.kind not in 'fiu':
        raise ValueError(f"Expected real {label} with shape {shape}.")
    array = np.asarray(array, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"Expected finite {label}.")
    return array


class ReflectedP1View:
    """Present a planar half-mesh and its reflection as one disconnected mesh.

    Provide the original 2D coordinates and triangle connectivity, before
    backend reordering. Reflect about x[axis] = origin. Coincident nodes on
    the reflection line stay *independent*, so an opening can be displayed.
    No constraints, tractions, symmetry assumptions or solving are added.

    Output fields are detached snapshots on the same serial display domain.
    Pass them to UnifiedXDMFTimeSeries as ordinary fields. Give displacement
    the name "Displacement" and use the writer's deformation_scale to display
    displaced coordinates; supply reference geometry here.
    """

    def __init__(self, coordinates, cells, *, axis=1, origin=0., comm=None):
        comm = MPI.COMM_WORLD if comm is None else comm
        if comm.size != 1:
            raise NotImplementedError("ReflectedP1View requires serial input arrays.")
        if not isinstance(axis, Integral) or isinstance(axis, bool) or axis not in (0, 1):
            raise ValueError("Reflection axis must be 0 or 1.")
        if not isinstance(origin, Real) or isinstance(origin, bool) or not np.isfinite(origin):
            raise ValueError("Reflection origin must be a finite coordinate.")
        if np.ndim(coordinates) != 2:
            raise ValueError("Expected planar coordinates of shape (nodes, 2).")
        self._nodes = len(coordinates)
        points = _real(coordinates, (self._nodes, 2), "coordinates")
        tri = np.asarray(cells)
        if (np.ma.isMaskedArray(cells) or tri.ndim != 2 or tri.shape[1] != 3 or not len(tri)
                or tri.dtype.kind not in "iu" or tri.min() < 0 or tri.max() >= self._nodes
                or len(np.unique(tri)) != self._nodes):
            raise ValueError("Expected valid triangle indices covering all input nodes.")
        tri = np.asarray(tri, dtype=np.int64)
        a, b, c = points[tri].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        if np.any(det == 0) or not np.isfinite(det).all():
            raise ValueError("Degenerate input triangle.")
        normal = points[:, axis]
        if normal.min() < origin < normal.max():
            raise ValueError("Input nodes must lie on one side of the reflection line.")
        reflected = points.copy()
        reflected[:, axis] = origin - (normal - origin)
        self.domain = mesh.from_arrays(
            coordinates=np.vstack([points, reflected]),
            cells=np.vstack([tri, tri[:, [1, 0, 2]] + self._nodes]),
            cell_type="triangle", comm=comm,
        )
        self._axis = axis
        self._cells = len(tri)
        self._space = spaces.vector_space(self.domain, degree=1)
        self._blocks = spaces.locate_input_nodes(self._space, np.arange(2 * self._nodes))
        self._transport = _CellFieldTransport(self.domain, np.arange(2 * self._cells))

    def nodal_vector(self, values, *, name):
        """Reflect a polar vector in input-node order; reverse only its normal component."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nodal field name must be a nonempty string.")
        data = _real(values, (self._nodes, 2), "nodal vectors")
        field = fem.Function(self._space, name=name)
        # Reflection preserves vector parity, not physical dimensions. Only
        # the documented displacement field may move the display mesh.
        field._agentfem_warp_compatible = name in ("Displacement", "U")
        target = field.x.array.reshape(-1, 2)
        target[self._blocks[:self._nodes]] = data
        mirror = self._blocks[self._nodes:]
        target[mirror] = data
        target[mirror, self._axis] *= -1
        field.x.scatter_forward()
        return field

    def tensor_component(self, values, *, component, name, scale=1.):
        """Reflect one polar 2D tensor component (both bases reflected), in cell order."""
        data = _real(values, (self._cells, 2, 2), "planar tensors")
        try:
            i, j = component
        except (TypeError, ValueError) as exc:
            raise ValueError("Use a pair of zero-based planar tensor indices.") from exc
        if any(not isinstance(k, Integral) or isinstance(k, bool) or k not in (0, 1)
               for k in (i, j)):
            raise ValueError("Use a pair of zero-based planar tensor indices.")
        if not isinstance(scale, Real) or isinstance(scale, bool) or not np.isfinite(scale):
            raise ValueError("Expected a finite scale for the component.")
        parity = -1 if (i == self._axis) != (j == self._axis) else 1
        return self.cell_scalar(data[:, i, j] * scale, name=name, parity=parity)

    def motion_fields(self, state, *fields, nodes, unit_system, first_piola=None, stress_unit=None):
        """Return reflected (field, unit) pairs for U, V and planar P11/P12/P21/P22.

        Supply an InputNodeMap in this view's original point order. The optional
        first_piola callback receives live block-order displacement and returns
        full cell tensors in the view's original cell order. The two shear
        components need not coincide. Only display stress units are converted.
        Pass the returned pairs directly to frames(). Even without a saved U,
        the accepted displacement supplies the mesh for deformed or cell-only
        output. No other vector may substitute for it.
        """
        from ..units import _STRESS_SCALES
        from ._series_observation import _DisplayPairs

        if not fields or len(set(fields)) != len(fields):
            raise ValueError("Request distinct fields for the display frame.")
        indices = {"P11": (0, 0), "P12": (0, 1), "P21": (1, 0), "P22": (1, 1)}
        tensors = None
        pairs = []
        for key in fields:
            if key in ("U", "V"):
                displacement = key == "U"
                values = nodes.values(state.u if displacement else state.v)
                unit = unit_system.length if displacement else f"{unit_system.length}/{unit_system.time}"
                name = "Displacement" if displacement else "Velocity"
                pairs.append((self.nodal_vector(values, name=name), unit))
            elif key in indices:
                unit = unit_system.stress if stress_unit is None else stress_unit
                if unit not in _STRESS_SCALES or unit_system.stress not in _STRESS_SCALES:
                    raise ValueError("Use known stress units for first Piola display.")
                if not callable(first_piola):
                    raise ValueError("First Piola fields require first_piola(displacement).")
                if tensors is None:
                    tensors = first_piola(nodes.dof_values(state.u))
                scale = _STRESS_SCALES[unit_system.stress] / _STRESS_SCALES[unit]
                name = f"{key}_{unit}" if unit in ("Pa", "kPa", "MPa", "GPa") else key
                pairs.append((self.tensor_component(
                    tensors, component=indices[key], scale=scale, name=name), unit))
            else:
                raise ValueError("Choose U, V, P11, P12, P21 or P22.")
        if "U" in fields:
            return tuple(pairs)
        geometry = self.nodal_vector(nodes.values(state.u), name="Displacement")
        return _DisplayPairs(pairs, geometry)

    def cell_scalar(self, values, *, name, parity=1):
        """Reflect a DG0 component in input-cell order: +1 even, -1 odd (e.g. XY shear)."""
        if (not isinstance(parity, Real) or isinstance(parity, bool)
                or parity not in (-1, 1)):
            raise ValueError("Reflection parity must be +1 or -1.")
        data = _real(values, (self._cells,), "cell scalars")
        return self._transport.field(np.concatenate([data, parity * data]), name=name)
