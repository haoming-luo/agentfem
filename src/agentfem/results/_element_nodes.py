# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Discontinuous element-node recovery for full integration Quad4 and Hex8."""
from dataclasses import dataclass

import numpy as np

from .core import FieldResult


@dataclass(frozen=True)
class ElementNodeField(FieldResult):
    """Cell-local DG1 or DG2 field. Each node retains one value per incident cell.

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

    def nodal_average(self, *, component=None, name=None):
        """Arithmetic average over all incident cells, including material boundaries.

        Explicit visualization/recovery only. The source is never changed.
        """
        from dolfinx import fem

        source = self.field.function_space
        mesh = source.mesh
        if mesh.comm.size != 1:
            raise NotImplementedError("Nodal averaging currently requires a serial mesh.")
        degree = source.ufl_element().degree
        shape = self.field.ufl_shape
        values = self.owned_values
        if component is not None:
            index = component if isinstance(component, tuple) else (component,)
            if len(index) != len(shape) or any(type(i) is not int or not 0 <= i < n
                                               for i, n in zip(index, shape)):
                raise ValueError("Invalid component for element-node field.")
            values = values[(slice(None), slice(None), *index)]
            shape = ()
        space = fem.functionspace(mesh, ("Lagrange", degree, shape))
        if not np.allclose(space.element.interpolation_points, source.element.interpolation_points):
            raise ValueError("Continuous and element-local interpolation points disagree.")
        nodes = space.dofmap.list.ravel()
        avg = fem.Function(space, name=name or self.name+"_AVERAGED")
        data = avg.x.array.reshape((-1, space.dofmap.bs))
        np.add.at(data, nodes, values.reshape((-1, data.shape[1])))
        data /= np.bincount(nodes, minlength=len(data))[:, None]
        return avg


def extrapolate_element_nodes(source, *, name=None, degree=1):
    """Extrapolate a QuadratureField or live quadrature FieldResult to element nodes.

    Invert Q1 at 2x2 (or 2x2x2) Gauss points, or Q2 on quadrilaterals
    at 3x3 points. No averaging, clipping, invariant calculation or mutation.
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
    if (type(degree) is not int or degree not in (1, 2)
            or (degree == 2 and cell != basix.CellType.quadrilateral)):
        raise ValueError("Use degree=1, or degree=2 on a quadrilateral.")
    gauss, _ = basix.make_quadrature(cell, 2*degree)
    points = source.points
    if (points.shape != gauss.shape or not np.all(np.sum(
            np.max(abs(points[:, None, :] - gauss), axis=-1) < 1.e-12, axis=0) == 1)):
        raise ValueError(f"Expected exactly {degree+1} Gauss points per reference axis.")
    values = source.owned_values
    if mesh.comm.allreduce(not np.isfinite(values).all(), op=MPI.LOR):
        raise ValueError("Cannot extrapolate nonfinite quadrature values.")
    # Tabulate in the source's actual point order, not an assumed Gauss ordering.
    basis = basix.create_element(basix.ElementFamily.P, cell, degree)
    interpolation = basis.tabulate(0, points)[0, :, :, 0]
    rule = np.linalg.inv(interpolation)
    space = fem.functionspace(mesh, ("DG", degree, source.value_shape))
    if not np.allclose(space.element.interpolation_points, basis.points):
        raise RuntimeError("Unexpected local DG node order.")
    label = name or (getattr(original, "name", source.function.name) + "_ELEMENT_NODES")
    field = fem.Function(space, name=label)
    count = mesh.topology.index_map(mesh.topology.dim).size_local
    blocks = values.reshape(count, len(points), source.component_count)
    nodes = space.dofmap.list[:count]
    field.x.array.reshape((-1, source.component_count))[nodes] = rule @ blocks
    field.x.scatter_forward()
    metadata = {
        "method": f"gauss_to_local_q{degree}_nodes", "source_field": source.function.name,
        "source_position": "integration_points", "target_position": "element_nodes",
        "target_space": f"DG{degree}", "nodal_extrapolation": True,
        "quadrature_point_count_per_cell": len(points), "vertex_order": "basix",
        "interelement_smoothing": False, "material_boundary_averaging": False,
    }
    if isinstance(original, FieldResult) and "component_names" in original.processing:
        metadata["component_names"] = original.processing["component_names"]
    return ElementNodeField(label, field, getattr(original, "unit", None),
                            "element_nodes", processing=metadata)
