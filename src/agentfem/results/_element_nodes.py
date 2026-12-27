# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Discontinuous element-node recovery for full integration Quad4 and Hex8."""
from dataclasses import dataclass

import numpy as np

from .core import FieldResult


@dataclass(frozen=True)
class ElementNodeField(FieldResult):
    """Cell-local DG1 field. Each shared vertex retains one value per incident cell.

    Arrays use owned local cell order, then Basix reference vertex order
    (x fastest, then y, then z), then the original value shape. Use
    owned_coordinates for physical positions, never assume global axes
    coincide with the reference axes. Use .field for section_resultant.
    """

    @property
    def _local_nodes(self):
        space = self.field.function_space
        mesh = space.mesh
        count = mesh.topology.index_map(mesh.topology.dim).size_local
        return space.dofmap.list[:count]

    @property
    def owned_coordinates(self):
        space = self.field.function_space
        return space.tabulate_dof_coordinates()[self._local_nodes, :space.mesh.geometry.dim]

    @property
    def owned_values(self):
        return self.field.x.array.reshape((-1, *self.field.ufl_shape))[self._local_nodes]


def extrapolate_element_nodes(source, *, name=None):
    """Extrapolate a QuadratureField or live quadrature FieldResult to element nodes.

    Invert the Q1 interpolation matrix at the actual 2x2 (or 2x2x2) Gauss
    points. No averaging, clipping, invariant calculation or state mutation.
    Overshoot is possible; these samples are not new integration-point data.
    """
    import basix
    from dolfinx import fem
    from mpi4py import MPI

    from ..constitutive.quadrature import QuadratureField

    original = source
    if isinstance(source, FieldResult) and source.location == "quadrature_points":
        source = source.sampling
    if not isinstance(source, QuadratureField):
        raise TypeError("Expected a live QuadratureField or its quadrature FieldResult.")
    mesh = source.function.function_space.mesh
    cell = mesh.basix_cell()
    if (cell not in (basix.CellType.quadrilateral, basix.CellType.hexahedron)
            or mesh.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1):
        raise ValueError("Element-node extrapolation requires Quad4 or Hex8 geometry.")
    gauss, _ = basix.make_quadrature(cell, 2)
    points = source.points
    if (points.shape != gauss.shape or not np.all(np.sum(
            np.max(abs(points[:, None, :] - gauss), axis=-1) < 1.e-12, axis=0) == 1)):
        raise ValueError("Expected exactly two Gauss points per reference axis.")
    values = source.owned_values
    if mesh.comm.allreduce(not np.isfinite(values).all(), op=MPI.LOR):
        raise ValueError("Cannot extrapolate nonfinite quadrature values.")
    # Tabulate in the source's actual point order, not an assumed Gauss ordering.
    basis = basix.create_element(basix.ElementFamily.P, cell, 1)
    interpolation = basis.tabulate(0, points)[0, :, :, 0]
    rule = np.linalg.inv(interpolation)
    space = fem.functionspace(mesh, ("DG", 1, source.value_shape))
    if not np.allclose(space.element.interpolation_points, basix.cell.geometry(cell)):
        raise RuntimeError("Unexpected local DG1 vertex order.")
    label = name or (getattr(original, "name", source.function.name) + "_ELEMENT_NODES")
    field = fem.Function(space, name=label)
    count = mesh.topology.index_map(mesh.topology.dim).size_local
    blocks = values.reshape(count, len(points), source.component_count)
    nodes = space.dofmap.list[:count]
    field.x.array.reshape((-1, source.component_count))[nodes] = rule @ blocks
    field.x.scatter_forward()
    metadata = {
        "method": "gauss_to_local_q1_nodes", "source_field": source.function.name,
        "source_position": "integration_points", "target_position": "element_nodes",
        "target_space": "DG1", "nodal_extrapolation": True,
        "quadrature_point_count_per_cell": len(points), "vertex_order": "basix",
        "interelement_smoothing": False, "material_boundary_averaging": False,
    }
    if isinstance(original, FieldResult) and "component_names" in original.processing:
        metadata["component_names"] = original.processing["component_names"]
    return ElementNodeField(label, field, getattr(original, "unit", None),
                            "element_nodes", processing=metadata)
