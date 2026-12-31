# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Static displacement method on conforming planar blocks."""

import numpy as np
import ufl

from .. import elements, fields, mesh, models, operators
from ..backends._conforming import solve_blocks
from ..elements._quad8 import quad8_displacement_element


def _node_indices(u, ids, xy):
    # Nodal carrier and geometry must share local order. Do not match by distance.
    dofs = u.space.dofmap.list
    nodes = np.full(u.space.dofmap.index_map.size_local, -1, dtype=int)
    nodes[dofs] = ids
    if (not np.array_equal(nodes[dofs], ids) or nodes.min() < 0 or
            len(np.unique(nodes)) != len(nodes) or not np.allclose(
                xy[nodes], u.space.tabulate_dof_coordinates()[:, :2], rtol=1.e-11, atol=1.e-11)):
        raise ValueError("Geometry and displacement cell maps must match.")
    return nodes


def _exterior(domain, ids, exterior, selector):
    from dolfinx.mesh import entities_to_geometry

    selected = mesh.locate_boundary_facets(domain, selector)
    if not len(selected):
        return selected
    # An edge internal to the joined body may be exterior to one block.
    geom = domain.geometry
    nv = 3 if ids.shape[1] in (3, 6) else 4
    v = np.full(len(geom.x), -1, dtype=int)
    v[geom.dofmaps[0][:, :nv]] = ids[:, :nv]
    endpoints = v[entities_to_geometry(domain, 1, selected, False)[:, :2]]
    if np.any(endpoints < 0):
        raise ValueError("Unsupported geometry numbering on a trace facet.")
    return selected[[tuple(sorted(row)) in exterior for row in endpoints]]


class ConformingElasticity:
    """Small-strain TRI6/QUAD8 or convex polygons, unit thickness.

    Uses a single material and a serial, real sparse direct solve. The mesh
    defines continuity by shared IDs, including quadratic edge DOFs. Optional
    quadrature maps each cell family to its UFL measure metadata.
    """

    def __init__(self, *, study, mesh, material, quadrature=None):
        from ..mesh import PolygonPatch, QuadraticPatch
        study.require(physics="solid_mechanics", analysis="linear_static")
        if study.dimension != 2 or study.assumption not in ("plane_strain", "plane_stress"):
            raise ValueError("ConformingElasticity needs a planar solid study.")
        if not isinstance(mesh, (QuadraticPatch, PolygonPatch)):
            raise TypeError("Use PlanarPatch.quadratic() or PolygonPatch for the conforming mesh.")
        rules = dict(quadrature or {})
        if rules.keys()-mesh.blocks.keys():
            raise ValueError("Specify quadrature for a present cell family only.")
        self.study = study
        self.mesh = mesh
        self._fixed = {}
        self._blocks = {}
        for kind, (domain, ids) in mesh.blocks.items():
            if domain.comm.size != 1:
                raise ValueError("ConformingElasticity is a single-rank reference procedure.")
            model = models.create(study=study, mesh=domain)
            model.material(material)
            opts = {"polygon": {}, "triangle": {"degree": 2}}.get(kind)
            if opts is None:
                opts = {"element": quad8_displacement_element()}
            u = model.field(fields.displacement(domain, **opts))
            nodes = _node_indices(u, ids, mesh.coordinates)
            mapping = (nodes[:, None]*2+np.arange(2)).ravel()
            metadata = dict(rules.get(kind, {}))
            if kind == "polygon":
                from ..operators._polygon import PolygonStiffness
                if metadata.keys()-{"quadrature_degree"}:
                    raise ValueError("Only sector quadrature_degree supported on polygons.")
                K = PolygonStiffness(mesh, material, study, nodes,
                                     metadata.get("quadrature_degree", 6))
            else:
                if kind in rules:
                    points, weights = elements.reference_quadrature(kind, metadata)
                    if "quadrature_points" in metadata:
                        metadata.update(quadrature_points=points.copy(),
                                        quadrature_weights=weights.copy())
                measure = ufl.dx(metadata=metadata)
                K = operators.stiffness_operator(u, material, study=study, measure=measure)
            self._blocks[kind] = (model, u, mapping, K)

    def displacement(self, kind):
        """Return the field of one cell family. Polygon interiors are for display only."""
        return self._blocks[kind][1]

    def polygon_stress(self, *, at=None):
        """Physical samples with (xx, yy, xy), or mean affine recovery at a vertex."""
        if "polygon" not in self._blocks:
            raise ValueError("A PolygonPatch is required.")
        _, u, _, op = self._blocks["polygon"]
        return op.stress(u, at=at)

    def fix(self, *, on, components=(0, 1), value=0.):
        """Prescribe a constant component value at all selected nodes."""
        selected = mesh.where(on)(self.mesh.coordinates.T)
        c = np.atleast_1d(components)
        if (selected.shape != (len(self.mesh.coordinates),) or not selected.any()
                or c.ndim != 1 or c.dtype.kind not in "iu" or not len(c)
                or not np.isin(c, [0, 1]).all() or not np.isfinite(float(value))):
            raise ValueError("Select nodes, valid planar components and a finite prescribed value.")
        ids = (2*np.flatnonzero(selected)[:, None]+c).ravel()
        if any(i in self._fixed and self._fixed[i] != value for i in ids):
            raise ValueError("Conflicting prescribed values.")
        self._fixed.update(dict.fromkeys(ids, float(value)))

    def traction(self, value, *, on):
        """Apply a constant global vector only to the assembled body's exterior."""
        self._surface_load("traction", value, on)

    def pressure(self, value, *, on):
        """Apply constant inward pressure on selected exterior edges."""
        self._surface_load("pressure", value, on)

    def _surface_load(self, kind_of_load, value, on):
        found = False
        for kind, (model, _, _, _) in self._blocks.items():
            domain, ids = self.mesh.blocks[kind]
            facets = _exterior(domain, ids, self.mesh.exterior, on)
            if not len(facets):
                continue
            tag = len(model.loads)+1
            region = mesh.tagged_boundary_region(domain, mesh.mark_facets(domain, facets, tag),
                                                 tag=tag, name=f"boundary_{tag}")
            getattr(model, kind_of_load)(value, on=region, name=f"{kind_of_load}_{tag}")
            found = True
        if not found:
            raise ValueError(f"{kind_of_load.title()} selector matches no exterior edge of the assembled body.")

    def solve_result(self, *, output=None, residual_tolerance=1.e-9):
        """Solve the joint system and publish displacement by cell type."""
        from ..results._conforming import planar_result

        if not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
            raise ValueError("Specify a positive finite residual tolerance.")
        terms = [(mapping, K, model.external_force(u) if model.loads else None)
                 for model, u, mapping, K in self._blocks.values()]
        solution, applied, reaction, energy, error = solve_blocks(
            terms, 2*len(self.mesh.coordinates), self._fixed, residual_tolerance)
        displacements = {}
        for kind, (_, u, mapping, _) in self._blocks.items():
            u.value.x.array[:] = solution[mapping]
            displacements[kind] = u
        return planar_result(study=self.study, grid=self.mesh, fields=displacements,
                             applied=applied, reaction=reaction, energy=energy, error=error, output=output)
