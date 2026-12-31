# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Mesh import, marking, and measure helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import io
from dolfinx import mesh
from mpi4py import MPI

from agentfem import dependencies
from agentfem import _mpi_collectives

from .mapped import (
    mapped_grid, mapped_grid_arrays, polyline, rectangular_surface, triangle_grid_connectivity,
    quarter_cylinder_grid, split_rectangle,
)
from .planar import PlanarPatch, PolygonPatch, QuadraticPatch, circular_arc
from ._quadratic import quadratic_nodes
from . import _tags
from .honeycomb import reentrant_honeycomb
from .grading import _structured_grid, generate_graded_gmsh, geometric_axis, graded_axis
from . import formats
from . import quality
from . import abaqus
from .compatibility import (
    CellCompatibility,
    TopologyCapability,
    TopologyCompatibility,
    compatibility_matrix,
    describe_cell,
    describe_topology,
)
from . import selectors as select
from .specs import SUPPORTED_GEOMETRIES, from_geometry_spec
from .regions import RegionSet
from .archive import ArrayMesh, read_array_mesh, exterior_regions, exterior_boundary
from .reconstruction import (
    CellGradientOperator,
    CellGradientReconstruction,
    CellGradientStencil,
    cell_gradient_operator,
    owned_cell_measures,
    reconstruct_cell_gradient,
)
from .neighborhood import (
    CellNeighborhood,
    CellNeighborhoodGeometry,
    CellPairDifference,
    CellStencilNeighborhood,
    InteriorFacetGeometry,
    InteriorFacetPair,
    cell_neighborhood,
    cell_neighborhood_geometry,
    cell_pair_directional_difference,
    cell_stencil_neighborhood,
)
from .selectors import Selector, ball, box, disk, everywhere, layer, plane, where

if TYPE_CHECKING:
    from .abaqus_migration import AbaqusMigrationPlan

audit_quality = quality.audit
cell_quality = quality.cell_quality
describe_geometry = quality.describe_geometry
GeometryIdentity = quality.GeometryIdentity
describe_cell_compatibility = describe_cell
describe_topology_compatibility = describe_topology

# A short public alias for configuration, GUI, and agent-authored models.
from_spec = from_geometry_spec


@dataclass(frozen=True)
class FEMMesh:
    """DOLFINx mesh plus optional cell and facet tags.

    The object can be unpacked as ``domain, cell_tags, facet_tags`` for simple
    application code.
    """

    domain: mesh.Mesh
    cell_tags: mesh.MeshTags | None = None
    facet_tags: mesh.MeshTags | None = None

    def __iter__(self):
        yield self.domain
        yield self.cell_tags
        yield self.facet_tags

    def summary(self) -> "MeshSummary":
        """Return a compact summary of the mesh and available tags."""

        return summarize_mesh(self.domain, self.cell_tags, self.facet_tags)


@dataclass(frozen=True)
class TagSummary:
    """Summary of integer mesh tags on one topological entity dimension."""

    entity_dim: int
    tags: tuple[int, ...]
    counts: dict[int, int]


@dataclass(frozen=True)
class MeshSummary:
    """Human- and agent-readable mesh summary."""

    geometric_dim: int
    topological_dim: int
    local_cells: int
    global_cells: int
    local_vertices: int
    global_vertices: int
    cell_type: str | None = None
    geometry_degree: int | None = None
    geometry: GeometryIdentity | None = None
    cell_tags: TagSummary | None = None
    facet_tags: TagSummary | None = None

    def as_dict(self) -> dict[str, object]:
        """Return a plain dictionary for logging, docs, or agent inspection."""

        return {
            "geometric_dim": self.geometric_dim,
            "topological_dim": self.topological_dim,
            "local_cells": self.local_cells,
            "global_cells": self.global_cells,
            "local_vertices": self.local_vertices,
            "global_vertices": self.global_vertices,
            "cell_type": self.cell_type,
            "geometry_degree": self.geometry_degree,
            "geometry": (
                None if self.geometry is None else self.geometry.summary()
            ),
            "cell_tags": None if self.cell_tags is None else self.cell_tags.counts,
            "facet_tags": None if self.facet_tags is None else self.facet_tags.counts,
        }


@dataclass(frozen=True)
class BoundaryRegion:
    """Named exterior boundary region on a mesh.

    ``selection`` makes the source of truth explicit. Geometric regions use a
    marker; tagged regions use imported facet ids; hybrid legacy regions use
    the facet tag for both weak terms and strong dof location and can be
    audited against their marker.
    """

    name: str
    domain: object
    marker: object | None
    tag: int
    facet_tags: object
    ds: object
    selection: str = "auto"

    def __post_init__(self) -> None:
        selected = str(self.selection).lower().replace("-", "_")
        if selected == "auto":
            if self.marker is None:
                selected = "tagged"
            elif self.facet_tags is None:
                selected = "geometric"
            else:
                selected = "hybrid"
        if selected not in {"geometric", "tagged", "hybrid"}:
            raise ValueError(
                "BoundaryRegion.selection must be geometric, tagged, or hybrid."
            )
        if selected == "geometric" and self.marker is None:
            raise ValueError("A geometric BoundaryRegion requires marker=....")
        if selected in {"tagged", "hybrid"} and self.facet_tags is None:
            raise ValueError("A tagged BoundaryRegion requires facet_tags=....")
        object.__setattr__(self, "selection", selected)

    @property
    def measure(self):
        """The selected UFL measure. Use ``v * face.measure``, without parentheses.

        UFL interprets the additional call ``face.measure()`` as a request
        for the entire exterior. Pass a custom measure to
        ``face.audit(measure=ds, strict=True)`` before using it in a load.
        """

        return self.ds(self.tag)

    @property
    def facets(self) -> np.ndarray:
        """Return local facet entities selected by this region's tag."""

        if self.facet_tags is None:
            return np.empty(0, dtype=np.int32)
        return np.asarray(self.facet_tags.find(self.tag), dtype=np.int32)

    def straight_path(self, *, origin, direction, tolerance=1e-12):
        """Return input node IDs, coordinates and distance along a serial 2D exterior line.

        Origin must be an endpoint. Connectivity, not coincident coordinates,
        determines adjacency. Reverse the tangent and exchange endpoints to reverse.
        """
        from dolfinx import mesh as dm
        grid = self.domain
        if (grid.comm.size != 1 or grid.topology.dim != 2 or grid.geometry.dim != 2
                or len(grid.geometry.cmaps) != 1 or grid.geometry.cmaps[0].degree != 1
                or not self.facets.size):
            raise ValueError("Expected a nonempty serial 2D linear boundary.")
        base, t = np.asarray(origin, float), np.asarray(direction, float)
        if (base.shape != (2,) or t.shape != (2,) or not np.isfinite([base, t]).all()
                or not np.isfinite(tolerance) or tolerance < 0 or not np.linalg.norm(t) > 0):
            raise ValueError("Require a finite origin, direction and nonnegative tolerance.")
        t = t / np.linalg.norm(t)
        grid.topology.create_connectivity(1, 2)
        if not np.isin(self.facets, dm.exterior_facet_indices(grid.topology)).all():
            raise ValueError("Only exterior facets are supported.")
        edges = dm.entities_to_geometry(grid, 1, self.facets, False)
        ids = np.unique(edges)
        xy = grid.geometry.x[ids, :2]
        s = (xy - base) @ t
        order = np.argsort(s)
        ids, xy, s = ids[order], xy[order], s[order]
        if (abs(s[0]) > tolerance or np.any(np.diff(s) <= tolerance)
                or np.any(np.abs((xy-base) @ [-t[1], t[0]]) > tolerance)):
            raise ValueError("Expected one straight boundary starting at origin.")
        chain = {tuple(sorted(pair)) for pair in zip(ids[:-1], ids[1:])}
        if len(edges) != len(chain) or chain != {tuple(sorted(pair)) for pair in edges}:
            raise ValueError("Disconnected or branched boundary.")
        return np.asarray(grid.geometry.input_global_indices)[ids], xy, s

    def extreme_vertex(self, axis: str | int, *, side: str) -> tuple[float, ...]:
        """Coordinates of the unique min or max vertex on this boundary.

        Collective on the mesh communicator. Count a shared vertex once;
        never break a tie by partition, local ordering or bounding box.
        """
        if side not in ("min", "max"):
            raise ValueError("Vertex side must be 'min' or 'max'.")
        domain = self.domain
        dim = domain.geometry.dim
        axis = _axis_id(axis, dim)
        fdim = domain.topology.dim - 1
        domain.topology.create_connectivity(fdim, 0)
        facets = self.facets
        vertices = mesh.compute_incident_entities(domain.topology, facets, fdim, 0)
        nodes = mesh.entities_to_geometry(domain, 0, vertices).ravel()
        xyz = domain.geometry.x[nodes, :dim]
        values = xyz[:, axis] if side == "min" else -xyz[:, axis]
        comm = domain.comm
        bound = comm.allreduce(float(np.min(values, initial=np.inf)), op=MPI.MIN)
        if not np.isfinite(bound):
            raise ValueError(f"No vertices on boundary {self.name!r}.")
        tolerance = _coordinate_tolerance(domain, axis, bound)
        candidates = np.flatnonzero(values - bound <= tolerance)
        ids = domain.topology.index_map(0).local_to_global(vertices[candidates])
        # Exchange at most one coordinate and two IDs per rank, even for
        # a whole edge tied along the requested axis.
        local = None if not ids.size else (int(ids.min()), int(ids.max()), tuple(xyz[candidates[0]]))
        hits = [item for item in comm.allgather(local) if item is not None]
        if min(i for i, _, _ in hits) != max(j for _, j, _ in hits):
            raise ValueError(f"Ambiguous {side} vertex on {self.name!r}; narrow the boundary.")
        return tuple(map(float, hits[0][2]))

    def audit(self, *, strict: bool = False, measure=None, traction=None) -> dict[str, object]:
        """Audit tags and optionally a UFL measure and constant Cartesian traction."""

        return audit_boundary_region(self, strict=strict, measure=measure, traction=traction)

    def summary(self) -> dict[str, object]:
        """Return a compact region summary."""

        return {
            "name": self.name,
            "kind": "boundary_region",
            "tag": self.tag,
            "selection": self.selection,
            "local_facets": int(len(self.facets)),
        }

    def to_ir(self) -> dict[str, object]:
        """Return the partition-neutral scientific definition of the region.

        ``local_facets`` remains useful runtime evidence in :meth:`summary`,
        but it changes with the MPI partition and therefore cannot identify a
        scientific boundary.  Geometric selectors retain their predicate
        contract; imported regions are identified by their canonical tag and
        selection mode, while executable UFL identities bind the actual tag
        membership used by an operator.
        """

        return {
            "name": self.name,
            "kind": "boundary_region",
            "tag": int(self.tag),
            "selection": self.selection,
            "selector": self.marker,
            "facet_tag_dimension": (
                None if self.facet_tags is None else int(self.facet_tags.dim)
            ),
        }


@dataclass(frozen=True)
class CellRegion:
    """Named cell/material region on a mesh.

    A cell region stores the tagged cell measure used for material-dependent
    domain integrals such as stiffness, mass, heat capacity, or body sources.
    """

    name: str
    domain: object
    tag: int
    cell_tags: object
    dx: object

    @property
    def measure(self):
        """Domain integration measure restricted to this cell region."""

        return self.dx(self.tag)

    def summary(self) -> dict[str, object]:
        """Return a compact region summary."""

        return {
            "name": self.name,
            "kind": "cell_region",
            "tag": self.tag,
        }


@dataclass(frozen=True)
class NodeRegion:
    """Named source-node region, including high-order geometry nodes."""

    name: str
    domain: object
    coordinates: np.ndarray
    source_labels: tuple[int, ...] = ()
    tolerance: float = 1.0e-9
    selection: str = "source_nodes"

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != self.domain.geometry.dim:
            raise ValueError("NodeRegion coordinates have incompatible shape.")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("NodeRegion coordinates must be finite.")
        if float(self.tolerance) <= 0.0:
            raise ValueError("NodeRegion tolerance must be positive.")
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(
            self,
            "source_labels",
            tuple(int(value) for value in self.source_labels),
        )

    def marker(self, x) -> np.ndarray:
        """Select finite-element dof coordinates matching source nodes."""

        selected = np.zeros(x.shape[1], dtype=bool)
        for coordinate in self.coordinates:
            selected |= np.all(
                np.isclose(
                    x[: self.domain.geometry.dim],
                    coordinate[:, None],
                    rtol=0.0,
                    atol=float(self.tolerance),
                ),
                axis=0,
            )
        return selected

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "node_region",
            "selection": self.selection,
            "global_nodes": len(self.source_labels),
            "source_labels": self.source_labels,
            "tolerance": float(self.tolerance),
        }


def _installed_domain(domain):
    """Reuse the structured-mesh kernels for Gmsh's identical vertex basis."""
    from dolfinx import has_petsc
    if has_petsc or domain.geometry.x.dtype != np.float64:
        return domain
    import basix
    import basix.ufl
    dim = domain.geometry.dim
    cell = domain.topology.cell_name()
    if dim != domain.topology.dim or cell not in {"triangle", "quadrilateral", "tetrahedron", "hexahedron"}:
        return domain
    coordinate = domain.ufl_domain().ufl_coordinate_element()
    equi = basix.ufl.element("Lagrange", cell, 1, shape=(dim,),
                             lagrange_variant=basix.LagrangeVariant.equispaced)
    if coordinate != equi:
        return domain
    gll = basix.ufl.element("Lagrange", cell, 1, shape=(dim,),
                            lagrange_variant=basix.LagrangeVariant.gll_warped)
    # Keep the original topology (so tags still apply), geometry dof map
    # and input node IDs. DOLFINx checks both the C++ and UFL basis.
    geom = domain.geometry
    element = fem.coordinate_element(gll.basix_element)
    mapped = mesh.create_geometry(geom.index_map(), geom.dofmaps[0], element,
                                  np.ascontiguousarray(geom.x[:, :dim]), geom.input_global_indices)
    cpp_mesh = type(domain._cpp_object)(domain.comm, domain.topology._cpp_object, mapped._cpp_object)
    return mesh.Mesh(cpp_mesh, ufl.Mesh(gll))


def import_gmsh_model(
    model,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    model_rank: int = 0,
    gdim: int = 3,
) -> FEMMesh:
    """Convert an in-memory Gmsh model to a DOLFINx mesh.

    The Gmsh model must already contain physical groups if cell and facet tags
    are required downstream.
    """

    # Keep the adapter import at the capability boundary. The AgentFEM mesh
    # namespace and all structured/XDMF paths remain independent of Gmsh.
    from dolfinx.io import gmsh as gmshio

    mesh_data = gmshio.model_to_mesh(model, comm, model_rank, gdim=gdim)
    return FEMMesh(_installed_domain(mesh_data.mesh), mesh_data.cell_tags, mesh_data.facet_tags)


def rectangle(
    lower,
    upper,
    cells,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    cell_type: str | mesh.CellType = "quadrilateral",
    end_spacing=None,
):
    """Create a structured 2D rectangular mesh.

    ``cell_type`` controls the geometric cell shape, such as ``"quadrilateral"``
    or ``"triangle"``. The finite-element interpolation degree is selected later
    when creating fields or spaces. For geometric grading, pass nominal end
    widths by axis, e.g. end_spacing={"x": (.1, 1.)}. See geometric_axis:
    the count stays fixed and the widths control the bias, not absolute sizes.
    """

    bounds = [np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)]
    return _structured_grid(mesh.create_rectangle, comm, bounds, list(cells),
                            _cell_type(cell_type), end_spacing)


def cuboid(
    lower,
    upper,
    cells,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    cell_type: str | mesh.CellType = "hexahedron",
    end_spacing=None,
):
    """Create a structured 3D cuboid mesh.

    The name remains distinct from :func:`box`, which is the long-standing
    axis-aligned region selector. Use ``cell_type="tetrahedron"`` when a
    simplicial subdivision is preferred. Optional end_spacing sets geometric
    grading per axis, as in rectangle, e.g. end_spacing={"z": (1., .1)}.
    """

    lower_point = np.asarray(lower, dtype=float)
    upper_point = np.asarray(upper, dtype=float)
    selected_cells = tuple(int(value) for value in cells)
    if lower_point.shape != (3,) or upper_point.shape != (3,):
        raise ValueError("cuboid lower and upper points must have three coordinates.")
    if len(selected_cells) != 3 or any(value <= 0 for value in selected_cells):
        raise ValueError("cuboid cells must contain three positive integers.")
    if np.any(upper_point <= lower_point):
        raise ValueError("cuboid upper coordinates must exceed lower coordinates.")
    return _structured_grid(mesh.create_box, comm, [lower_point, upper_point],
                            list(selected_cells), _cell_type(cell_type), end_spacing)


def _cell_type(cell_type: str | mesh.CellType):
    if isinstance(cell_type, mesh.CellType):
        return cell_type
    try:
        return getattr(mesh.CellType, cell_type)
    except AttributeError as exc:
        raise ValueError(f"Unknown cell type: {cell_type!r}.") from exc


def read_gmsh_mesh(
    path: str | Path,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    model_rank: int = 0,
    gdim: int = 3,
) -> FEMMesh:
    """Read a ``.msh`` file with Gmsh and convert it to a DOLFINx mesh."""

    gmsh = require_gmsh()

    path = Path(path)
    was_initialized = gmsh.isInitialized()
    if not was_initialized:
        gmsh.initialize()
    try:
        if comm.rank == model_rank:
            gmsh.open(str(path))
        return import_gmsh_model(gmsh.model, comm, model_rank=model_rank, gdim=gdim)
    finally:
        if not was_initialized:
            gmsh.finalize()


def require_gmsh():
    """Return the optional Gmsh Python API used only for direct Gmsh import."""

    return dependencies.require(
        "gmsh",
        extra="gmsh",
        capability="Reading a Gmsh model or .msh file through the Gmsh API",
    )


def optional_mesh_capabilities() -> tuple[dependencies.DependencyStatus, ...]:
    """Return availability of optional mesh-format integrations."""

    return (
        dependencies.status(
            "meshio",
            extra="mesh-formats",
            capability="External CAE mesh conversion",
        ),
        dependencies.status(
            "gmsh",
            extra="gmsh",
            capability="Gmsh model and .msh import",
        ),
    )


def read_xdmf_mesh(
    path: str | Path,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    mesh_name: str = "mesh",
    cell_tags_name: str | None = None,
    facet_tags_name: str | None = None,
) -> FEMMesh:
    """Read a DOLFINx XDMF mesh and optional cell/facet meshtags."""

    path = Path(path)
    with io.XDMFFile(comm, str(path), "r") as xdmf:
        domain = xdmf.read_mesh(name=mesh_name)
        cell_tags = None
        facet_tags = None
        tdim = domain.topology.dim
        if cell_tags_name is not None:
            domain.topology.create_connectivity(tdim, tdim)
            cell_tags = xdmf.read_meshtags(domain, name=cell_tags_name)
        if facet_tags_name is not None:
            domain.topology.create_connectivity(tdim - 1, tdim)
            facet_tags = xdmf.read_meshtags(domain, name=facet_tags_name)
    return FEMMesh(domain, cell_tags, facet_tags)


def write_xdmf_mesh(
    path: str | Path,
    domain,
    comm: MPI.Comm | None = None,
    *,
    mode: str = "w",
) -> None:
    """Write a DOLFINx mesh to XDMF."""

    path = Path(path)
    comm = comm or domain.comm
    with io.XDMFFile(comm, str(path), mode) as xdmf:
        xdmf.write_mesh(domain)


def convert_external_mesh_to_xdmf(*args, **kwargs):
    """Convert Abaqus/NASTRAN/COMSOL-like external meshes to XDMF.

    This is a convenience entry point that delegates to
    ``agentfem.mesh.formats.convert_to_xdmf``. It requires the optional
    dependency ``meshio`` only when called.
    """

    from .formats import convert_to_xdmf

    return convert_to_xdmf(*args, **kwargs)


def convert_external_mesh_bundle(*args, **kwargs):
    """Convert selected source topologies into explicit solver-domain files."""

    return formats.convert_topology_bundle(*args, **kwargs)


def inspect_external_mesh(path, *, input_format: str | None = None):
    """Inventory external element blocks and named sets before conversion."""

    return formats.inspect_external_mesh(path, input_format=input_format)


def inspect_abaqus_input(path: str | Path) -> abaqus.AbaqusMigrationReport:
    """Inventory Abaqus engineering semantics before conversion or solving."""

    return abaqus.inspect_input(path)


def inspect_abaqus_source_graph(path: str | Path) -> abaqus.AbaqusSourceGraph:
    """Resolve and fingerprint nested Abaqus input sources without flattening."""

    return abaqus.read_source_graph(path)


def plan_abaqus_migration(path: str | Path) -> "AbaqusMigrationPlan":
    """Build a scope-aware Abaqus migration plan without solving."""

    from . import abaqus_migration

    return abaqus_migration.plan(path)


def create_abaqus_migration_project(
    source: str | Path,
    destination: str | Path,
    *,
    name: str | None = None,
    created_with: str = "unknown",
    user_material_sources: dict[str, str | Path] | None = None,
) -> dict[str, object]:
    """Create a fail-closed AgentFEM project from inspected Abaqus sources."""

    from . import abaqus_migration

    return abaqus_migration.create_project(
        source,
        destination,
        name=name,
        created_with=created_with,
        user_material_sources=user_material_sources,
    )


def assess_abaqus_native_lowering(path: str | Path):
    """Assess whether an Abaqus source fits the reviewed native subset."""

    from . import abaqus_lowering
    from . import abaqus_migration

    return abaqus_lowering.assess(abaqus_migration.plan(path))


def lower_abaqus_migration_project(
    project: str | Path,
    *,
    reviewed_by: str,
    unit_system: str,
    activate: bool = False,
    force: bool = False,
) -> dict[str, object]:
    """Emit an explicitly reviewed native draft from a migration project."""

    from . import abaqus_lowering

    return abaqus_lowering.lower_project(
        project,
        reviewed_by=reviewed_by,
        unit_system=unit_system,
        activate=activate,
        force=force,
    )


def supported_abaqus_element_types(*, family: str | None = None) -> tuple[str, ...]:
    """Return Abaqus declarations with explicit AgentFEM import semantics."""

    return abaqus.supported_element_types(family=family)


def split_gmsh_physical_interface(*args, **kwargs):
    """Lower named Gmsh physical cell/surface groups to a split interface."""

    return formats.split_gmsh_physical_interface(*args, **kwargs)


def read_abaqus_mesh(
    path: str | Path,
    converted_path: str | Path,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    cell_type: str | None = None,
    reuse_conversion: bool = True,
) -> abaqus.AbaqusMeshImport:
    """Convert and read an Abaqus mesh while retaining source node labels.

    ``path`` may use a nonstandard extension such as ``.dat``; the reader
    explicitly selects Abaqus keyword syntax rather than guessing by suffix.
    """

    source = Path(path)
    converted = Path(converted_path)
    if comm.rank == 0:
        converted.parent.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    nodes = abaqus.read_node_table(source)
    conversion = None
    conversion_error = None
    if comm.rank == 0:
        try:
            conversion = (
                formats.reusable_conversion(source, converted, cell_type=cell_type)
                if reuse_conversion
                else None
            )
            if conversion is None:
                conversion = formats.convert_abaqus_inp_to_xdmf(
                    source,
                    converted,
                    cell_type=cell_type,
                )
        except Exception as exc:  # broadcast avoids stranding non-root ranks
            conversion_error = (type(exc).__name__, str(exc))
    conversion, conversion_error = comm.bcast(
        (conversion, conversion_error),
        root=0,
    )
    if conversion_error is not None:
        error_type, message = conversion_error
        raise RuntimeError(
            f"Abaqus mesh conversion failed on MPI rank zero "
            f"({error_type}): {message}"
        )
    comm.barrier()
    imported = read_converted_xdmf(conversion, comm=comm)
    if comm.size == 1 and nodes.labels.size != imported.domain.geometry.x.shape[0]:
        raise ValueError(
            "Abaqus node count does not match the converted DOLFINx geometry: "
            f"{nodes.labels.size} source nodes versus "
            f"{imported.domain.geometry.x.shape[0]} geometry nodes."
        )
    return abaqus.AbaqusMeshImport(imported, nodes, conversion)


def external_mesh_formats() -> dict[str, str]:
    """Return common external formats supported through optional ``meshio``."""

    return formats.describe_supported_external_formats()


def read_converted_xdmf(
    conversion,
    comm: MPI.Comm = MPI.COMM_WORLD,
    *,
    mesh_name: str = "Grid",
    tag_grid_name: str = "Grid",
) -> FEMMesh:
    """Read a :class:`mesh.formats.MeshConversionResult` into DOLFINx.

    meshio writes named set values as XDMF attributes on a grid. DOLFINx
    distinguishes the grid ``name`` from ``attribute_name``; this helper owns
    that interoperability detail for both cell and separate facet files.
    """

    with io.XDMFFile(comm, str(conversion.mesh_path), "r") as xdmf:
        try:
            domain = xdmf.read_mesh(name=mesh_name)
        except RuntimeError as exc:
            compatibility = describe_cell_compatibility(conversion.cell_type)
            maturity = compatibility.import_maturity
            if compatibility.solver_ready:
                interpretation = (
                    "This is a verified route, so the failure indicates an "
                    "I/O runtime or file regression."
                )
            elif maturity == "conditional":
                interpretation = (
                    "This is a conditional geometry route and is not yet a "
                    "supported DOLFINx solver import."
                )
            else:
                interpretation = (
                    "This cell layout is blocked because AgentFEM has no "
                    "declared DOLFINx solver route for it."
                )
            raise RuntimeError(
                "DOLFINx could not read converted cell type "
                f"{conversion.cell_type!r} (AgentFEM maturity={maturity!r}). "
                f"{interpretation} Underlying reader error: {exc}"
            ) from exc
        cell_tags = None
        if conversion.region_tags:
            tdim = domain.topology.dim
            domain.topology.create_connectivity(tdim, tdim)
            cell_tags = xdmf.read_meshtags(
                domain,
                name=tag_grid_name,
                attribute_name="agentfem_region",
            )

    facet_tags = None
    if conversion.facet_path is not None and conversion.boundary_tags:
        with io.XDMFFile(comm, str(conversion.facet_path), "r") as xdmf:
            tdim = domain.topology.dim
            domain.topology.create_connectivity(tdim - 1, tdim)
            facet_tags = xdmf.read_meshtags(
                domain,
                name=tag_grid_name,
                attribute_name="agentfem_boundary",
            )
    return FEMMesh(domain, cell_tags, facet_tags)


def summarize_tags(tags) -> TagSummary | None:
    """Summarize a DOLFINx meshtags object."""

    if tags is None:
        return None
    values, counts = np.unique(np.asarray(tags.values, dtype=np.int32), return_counts=True)
    counts_by_tag = {int(tag): int(count) for tag, count in zip(values, counts)}
    return TagSummary(
        entity_dim=int(tags.dim),
        tags=tuple(int(tag) for tag in values),
        counts=counts_by_tag,
    )


def summarize_mesh(domain, cell_tags=None, facet_tags=None) -> MeshSummary:
    """Return local/global mesh size and tag summaries."""

    tdim = domain.topology.dim
    domain.topology.create_entities(0)
    domain.topology.create_entities(tdim)
    cell_map = domain.topology.index_map(tdim)
    vertex_map = domain.topology.index_map(0)
    local_cells = cell_map.size_local
    local_vertices = vertex_map.size_local
    global_cells = domain.comm.allreduce(local_cells, op=MPI.SUM)
    global_vertices = domain.comm.allreduce(local_vertices, op=MPI.SUM)
    return MeshSummary(
        geometric_dim=domain.geometry.dim,
        topological_dim=tdim,
        local_cells=local_cells,
        global_cells=global_cells,
        local_vertices=local_vertices,
        global_vertices=global_vertices,
        cell_type=str(domain.topology.cell_name()),
        geometry_degree=int(domain.geometry.cmaps[0].degree),
        geometry=describe_geometry(domain),
        cell_tags=summarize_tags(cell_tags),
        facet_tags=summarize_tags(facet_tags),
    )


def require_tags(
    tags,
    required: int | tuple[int, ...] | list[int],
    *,
    name: str = "tags",
    comm=None,
) -> None:
    """Raise if required tags are absent globally.

    A valid distributed physical group may have no local entities on one MPI
    rank, so callers that own a mesh should pass its communicator.
    """

    values = () if tags is None else tags.values
    _require_available(values, required, name, comm)


def _require_available(values, required, name, comm, error=None):
    required_tags = (required,) if isinstance(required, (int, np.integer)) else tuple(required)
    local_available = set(int(tag) for tag in np.unique(values))
    if comm is None:
        available = local_available
    else:
        reports = _mpi_collectives.object_allgather(comm, (error, tuple(sorted(local_available))))
        for problem, _ in reports:
            if problem:
                raise ValueError(problem)
        available = set().union(*(labels for _, labels in reports))
    missing = [tag for tag in required_tags if tag not in available]
    if missing:
        raise ValueError(
            f"Missing required {name}: {missing}. "
            f"Available {name}: {sorted(available)}."
        )


def _require_region(domain, tags, tag, dim, name):
    # Share a local error in the existing tag-presence collective. Ghosts
    # are valid, but only owners can contribute to an integral.
    topology = domain.topology._cpp_object
    try:
        _tags.check_tags(tags, topology, dim, tag)
    except ValueError as exc:
        values, error = (), str(exc)
    else:
        owned = topology.index_map(dim).size_local if tags.indices.size else 0
        values, error = tags.values[:np.searchsorted(tags.indices, owned)], None
    _require_available(values, tag, name, domain.comm, error)


def require_cell_tags(
    cell_tags,
    required: int | tuple[int, ...] | list[int],
    *,
    comm=None,
) -> None:
    """Require cell/material region tags."""

    require_tags(cell_tags, required, name="cell tags", comm=comm)


def require_facet_tags(
    facet_tags,
    required: int | tuple[int, ...] | list[int],
    *,
    comm=None,
) -> None:
    """Require boundary/facet tags."""

    require_tags(facet_tags, required, name="facet tags", comm=comm)


def boundary(domain, marker, *, name: str = "boundary", tag: int = 1) -> BoundaryRegion:
    """Create a named exterior boundary region from a geometric marker."""

    _tags.check_marker(tag)
    marker = where(marker)
    ds, facet_tags = tagged_boundary_measure(domain, marker, tag=tag)
    return BoundaryRegion(
        name=name,
        domain=domain,
        marker=marker,
        tag=tag,
        facet_tags=facet_tags,
        ds=ds,
        selection="geometric",
    )


def tagged_boundary_region(
    domain,
    facet_tags,
    *,
    tag: int,
    name: str = "tagged_boundary",
    marker=None,
) -> BoundaryRegion:
    """Create a boundary whose canonical selection is an imported facet tag.

    ``marker`` is optional and, when supplied, is retained only as independent
    audit evidence. Strong constraints and weak loads both consume ``tag``.
    """

    _require_region(domain, facet_tags, int(tag), domain.topology.dim - 1, "facet tags")
    return BoundaryRegion(
        name=str(name),
        domain=domain,
        marker=marker,
        tag=int(tag),
        facet_tags=facet_tags,
        ds=boundary_measure(domain, facet_tags),
        selection="tagged" if marker is None else "hybrid",
    )


def audit_boundary_region(
    region: BoundaryRegion,
    *,
    strict: bool = False,
    measure=None,
    traction=None,
) -> dict[str, object]:
    """Inspect a boundary's identity, size, orientation, and tag/marker agreement.

    Imported physical tags are the canonical identity for tagged and hybrid
    regions. A marker attached to a hybrid region is independent audit evidence,
    never a second silently competing definition. Supply the actual UFL
    measure used in a custom load form to check its selection. The optional
    uniform Cartesian traction gives the intended resultant on the selected
    reference geometry, per unit depth in a planar 2D mesh. No amplitude,
    shell thickness or axisymmetric weighting is inferred.
    """

    domain = region.domain
    comm = domain.comm
    fdim = domain.topology.dim - 1
    domain.topology.create_entities(fdim)
    facet_map = domain.topology.index_map(fdim)
    owned_limit = facet_map.size_local

    tagged = np.unique(region.facets)
    tagged_owned = tagged[tagged < owned_limit]
    geometric_owned = None
    if region.marker is not None:
        geometric = np.unique(
            mesh.locate_entities_boundary(domain, fdim, region.marker)
        )
        geometric_owned = geometric[geometric < owned_limit]

    local_tagged = int(tagged_owned.size)
    global_tagged = int(comm.allreduce(local_tagged, op=MPI.SUM))
    evidence: dict[str, object] = {
        "name": region.name,
        "tag": int(region.tag),
        "selection": region.selection,
        "local_tagged_facets": local_tagged,
        "global_tagged_facets": global_tagged,
    }

    if geometric_owned is not None:
        marker_only = np.setdiff1d(geometric_owned, tagged_owned, assume_unique=True)
        tag_only = np.setdiff1d(tagged_owned, geometric_owned, assume_unique=True)
        global_geometric = int(comm.allreduce(geometric_owned.size, op=MPI.SUM))
        global_marker_only = int(comm.allreduce(marker_only.size, op=MPI.SUM))
        global_tag_only = int(comm.allreduce(tag_only.size, op=MPI.SUM))
        evidence.update(
            {
                "global_geometric_facets": global_geometric,
                "marker_only_facets": global_marker_only,
                "tag_only_facets": global_tag_only,
                "consistent": global_marker_only == 0 and global_tag_only == 0,
            }
        )
    else:
        evidence["consistent"] = None

    local_measure = fem.assemble_scalar(fem.form(1.0 * region.measure))
    evidence["measure"] = float(comm.allreduce(local_measure, op=MPI.SUM))

    normal = ufl.FacetNormal(domain)
    normal_result = []
    for component in range(domain.geometry.dim):
        local = fem.assemble_scalar(fem.form(normal[component] * region.measure))
        normal_result.append(float(comm.allreduce(local, op=MPI.SUM)))
    evidence["integrated_normal"] = tuple(normal_result)

    if tagged_owned.size:
        midpoints = mesh.compute_midpoints(domain, fdim, tagged_owned)
        local_min = np.min(midpoints[:, : domain.geometry.dim], axis=0)
        local_max = np.max(midpoints[:, : domain.geometry.dim], axis=0)
    else:
        local_min = np.full(domain.geometry.dim, np.inf)
        local_max = np.full(domain.geometry.dim, -np.inf)
    global_min = np.empty_like(local_min)
    global_max = np.empty_like(local_max)
    comm.Allreduce(local_min, global_min, op=MPI.MIN)
    comm.Allreduce(local_max, global_max, op=MPI.MAX)
    evidence["midpoint_bounds"] = (
        None
        if not np.all(np.isfinite(global_min))
        else (tuple(global_min.tolist()), tuple(global_max.tolist()))
    )

    problems = []
    if comm.size > 1:
        measure_mode = (measure is not None, isinstance(measure, ufl.Measure))
        modes = _mpi_collectives.object_allgather(comm, measure_mode)
        if any(mode != measure_mode for mode in modes):
            raise ValueError("Boundary audit requires the same measure mode on every rank.")
    if measure is not None:
        if not isinstance(measure, ufl.Measure):
            raise TypeError("measure must be a UFL Measure, e.g. face.measure.")
        expected = region.measure
        selected_id = measure.subdomain_id()
        matches = (
            measure.integral_type() == expected.integral_type()
            and selected_id == expected.subdomain_id()
            and measure.ufl_domain() == expected.ufl_domain()
            and measure.subdomain_data() is expected.subdomain_data()
        )
        evidence["measure_tag"] = selected_id
        evidence["measure_matches_region"] = bool(comm.allreduce(matches, op=MPI.LAND))
        if not evidence["measure_matches_region"]:
            problems.append(
                f"measure does not match boundary tag {region.tag}; use face.measure, "
                "not face.measure() (UFL resets the selection to the entire exterior)"
            )
    if traction is not None:
        vector = np.asarray(traction, dtype=float)
        if vector.shape != (domain.geometry.dim,) or not np.isfinite(vector).all():
            raise ValueError("traction must contain one finite value per spatial dimension.")
        evidence["reference_traction"] = tuple(vector.tolist())
        evidence["selected_region_resultant"] = tuple((vector * evidence["measure"]).tolist())
    if global_tagged == 0:
        problems.append("selects no facets")
    if evidence.get("consistent") is False:
        problems.append(
            "tag and marker disagree "
            f"(marker-only={evidence['marker_only_facets']}, "
            f"tag-only={evidence['tag_only_facets']})"
        )
    evidence["valid"] = not problems
    evidence["issues"] = tuple(problems)
    if strict and problems:
        raise ValueError(f"Boundary {region.name!r} failed audit: {'; '.join(problems)}.")
    return evidence


def face(
    domain,
    *,
    axis: str | int,
    value: float,
    name: str | None = None,
    tag: int = 1,
    tolerance: float | None = None,
) -> BoundaryRegion:
    """Create a planar exterior boundary region such as ``x = 0``.

    This is the common application-level shortcut for rectangular/box-like
    domains. Only the selected axis determines the default tolerance.
    Set ``tolerance=0`` for exact matching, or supply a physical distance for
    noisy imported coordinates. For curved regions use ``boundary(domain, marker)``.
    """

    axis_id = _axis_id(axis, domain.geometry.dim)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Face coordinate must be finite.")
    atol = _coordinate_tolerance(domain, axis_id, value) if tolerance is None else float(tolerance)
    if not np.isfinite(atol) or atol < 0.:
        raise ValueError("Face tolerance must be finite and non-negative.")
    label = name or f"{_axis_name(axis_id)}_{value:g}"
    marker = select.plane(axis_id, value, tolerance=atol)
    return boundary(domain, where(marker, name=label), name=label, tag=tag)


def boundary_region(domain, marker, *, name: str = "boundary", tag: int = 1) -> BoundaryRegion:
    """Alias for ``boundary`` when a more explicit name reads better."""

    return boundary(domain, marker, name=name, tag=tag)


def cell_region(domain, cell_tags=None, *, tag: int, name: str = "cell_region", marker=None) -> CellRegion:
    """Create a named cell/material region.

    Pass existing ``cell_tags`` from an imported mesh, or pass a geometric
    ``marker`` to locate and tag cells directly.
    """

    if cell_tags is None:
        if marker is None:
            raise ValueError("cell_region requires cell_tags or marker.")
        _tags.check_marker(tag)
        cell_tags = mark_cells(domain, locate_cells(domain, marker), tag)
    else:
        _require_region(domain, cell_tags, tag, domain.topology.dim, "cell tags")
    return CellRegion(
        name=name,
        domain=domain,
        tag=tag,
        cell_tags=cell_tags,
        dx=cell_measure(domain, cell_tags),
    )


def region_measure(location):
    """Return a region's restricted measure or pass through a measure."""

    return location.measure if hasattr(location, "measure") else location


def region_marker(location):
    """Return a region's marker or pass through a marker callable."""

    return location.marker if hasattr(location, "marker") else location


def cells(domain, *, name: str, where, tag: int = 1) -> CellRegion:
    """Create a named cell region from a selector."""

    return cell_region(domain, tag=tag, name=name, marker=where)


def partition_cells(domain, **regions) -> RegionSet:
    """Partition mesh cells into named cell regions.

    The input values are selectors or vectorized coordinate predicates. Every
    local cell must belong to exactly one region. Internally this creates
    cell tags, but user code receives named ``CellRegion`` objects.
    """

    if not regions:
        raise ValueError("partition_cells requires at least one named region.")
    tag_to_name = {tag: name for tag, name in enumerate(regions, start=1)}
    tag_to_selector = {
        tag: where(regions[name], name=name)
        for tag, name in tag_to_name.items()
    }
    cell_tags = mark_cell_regions(domain, tag_to_selector)
    # One presence exchange for the complete partition. mark_cell_regions
    # uses only owned cells and assigns one tag per cell in this topology.
    require_cell_tags(cell_tags, tuple(tag_to_name), comm=domain.comm)
    dx = cell_measure(domain, cell_tags)
    region_objects = {
        name: CellRegion(name=name, domain=domain, tag=tag, cell_tags=cell_tags, dx=dx)
        for tag, name in tag_to_name.items()
    }
    return RegionSet(domain=domain, regions=region_objects, tags=cell_tags, kind="cell")


def partition_boundaries(domain, **regions) -> RegionSet:
    """Create disjoint named exterior regions sharing one facet-tag table.

    A common table allows loads on several regions to appear in one UFL
    form. Selectors may share vertices, but must not select the same facet.
    """
    if not regions:
        raise ValueError("partition_boundaries requires at least one named boundary.")
    selectors = {name: where(selector, name=name) for name, selector in regions.items()}
    facets = [locate_boundary_facets(domain, selector) for selector in selectors.values()]
    indices = np.concatenate(facets).astype(np.int32)
    overlap = np.unique(indices).size != indices.size
    if domain.comm.allreduce(int(overlap), op=MPI.MAX):
        raise ValueError("Boundary partitions must not overlap on any facet.")
    values = np.concatenate([np.full(f.size, tag, dtype=np.int32)
                             for tag, f in enumerate(facets, start=1)])
    order = np.argsort(indices)
    tags = mesh.meshtags(domain, domain.topology.dim - 1, indices[order], values[order])
    ds = boundary_measure(domain, tags)
    region_objects = {
        name: BoundaryRegion(name=name, domain=domain, marker=selector, tag=tag,
                             facet_tags=tags, ds=ds, selection="geometric")
        for tag, (name, selector) in enumerate(selectors.items(), start=1)
    }
    return RegionSet(domain=domain, regions=region_objects, tags=tags, kind="boundary")


def locate_cells(domain, marker, *, by="vertices"):
    """Locate cells by all vertices (default) or by owned-cell centroids.

    ``by="centroid"`` selects a physical sampling window even if no whole
    element lies inside it. It returns owned cells only, avoiding duplicate
    contributions when averaging integration-point data across MPI ranks.
    The default retains DOLFINx entity-location semantics, including ghosts.
    """
    selector = where(marker)
    if by == "vertices":
        return mesh.locate_entities(domain, domain.topology.dim, selector)
    if by != "centroid":
        raise ValueError("Cell selection by must be 'vertices' or 'centroid'.")
    dimension = domain.topology.dim
    owned = domain.topology.index_map(dimension).size_local
    cells = np.arange(owned, dtype=np.int32)
    points = mesh.compute_midpoints(domain, dimension, cells)
    selected = np.asarray(selector(points.T), dtype=bool)
    if selected.shape != (owned,):
        raise ValueError("A centroid selector must return one boolean per owned cell.")
    return cells[selected]


def mark_cells(domain, cells, tag: int):
    """Create cell meshtags for a set of cells."""

    return _mark_entities(domain, domain.topology.dim, cells, tag)


def _mark_entities(domain, dim, entities, tag):
    indices = np.asarray(entities)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("AFM-FORM-REGION: expected one-dimensional integer entity indices.")
    indices = np.sort(indices)
    _tags.check_indices(indices, domain.topology._cpp_object, dim)
    return mesh.meshtags(domain, dim, indices.astype(np.int32, copy=False),
                         np.full(len(indices), tag, dtype=np.int32))


def mark_cell_regions(domain, tag_to_marker: dict[int, object]):
    """Create cell meshtags from several geometric cell markers.

    Each marker should select one material/domain region. Regions must not
    overlap on the same local mesh partition, and every local cell must be
    selected by exactly one marker. Markers are evaluated at cell midpoints so
    complementary material definitions do not leave untagged interface cells.
    """

    tdim = domain.topology.dim
    cell_map = domain.topology.index_map(tdim)
    cells = np.arange(cell_map.size_local, dtype=np.int32)
    midpoints = mesh.compute_midpoints(domain, tdim, cells).T
    values = np.full(len(cells), -1, dtype=np.int32)
    for tag, marker in tag_to_marker.items():
        selector = where(marker)
        selected = np.asarray(selector(midpoints), dtype=bool)
        if selected.shape != values.shape:
            raise ValueError(
                "Cell region marker must return one boolean per cell midpoint. "
                f"Expected shape {values.shape}, got {selected.shape}."
            )
        overlap = selected & (values >= 0)
        if np.any(overlap):
            sample = cells[overlap][:5].tolist()
            raise ValueError(f"Cell region markers overlap on cells: {sample}.")
        values[selected] = int(tag)
    if len(tag_to_marker) == 0:
        raise ValueError("mark_cell_regions requires at least one marker.")
    missing = values < 0
    if np.any(missing):
        sample = cells[missing][:5].tolist()
        raise ValueError(f"Cell region markers leave untagged cells: {sample}.")
    order = np.argsort(cells)
    return mesh.meshtags(domain, tdim, cells[order], values[order])


def tag_field(domain, tags, *, name: str = "Tag"):
    """Create a DG0 visualization field from cell tags.

    The current implementation supports cell tags. It is useful for writing
    material ids, partitions, or element groups to XDMF for ParaView inspection.
    """

    if tags is None:
        raise ValueError("tag_field requires a MeshTags object.")
    if int(tags.dim) != int(domain.topology.dim):
        raise ValueError(
            "tag_field currently supports cell tags only. "
            f"Got tag dimension {tags.dim}, mesh cell dimension {domain.topology.dim}."
        )
    Q = fem.functionspace(domain, ("DG", 0))
    result = fem.Function(Q, name=name)
    values = result.x.array
    dofmap = Q.dofmap
    for cell, tag in zip(tags.indices, tags.values):
        values[dofmap.cell_dofs(int(cell))] = float(tag)
    result.x.scatter_forward()
    return result


def locate_boundary_facets(domain, marker):
    """Locate exterior facets using a geometrical marker."""

    facet_dim = domain.topology.dim - 1
    return mesh.locate_entities_boundary(domain, facet_dim, where(marker))


def mark_facets(domain, facets, tag: int):
    """Create a meshtags object for a set of facets."""

    return _mark_entities(domain, domain.topology.dim - 1, facets, tag)


def mark_boundary_facets(domain, marker, tag: int):
    """Locate and tag exterior facets in one step."""

    return mark_facets(domain, locate_boundary_facets(domain, marker), tag)


def boundary_measure(domain, facet_tags=None):
    """Create a boundary integration measure."""

    return ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)


def cell_measure(domain, cell_tags=None):
    """Create a domain integration measure."""

    return ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)


def facet_normal(domain):
    """Return the outward facet normal for boundary models."""

    return ufl.FacetNormal(domain)


def tagged_boundary_measure(domain, marker, tag: int):
    """Locate/tag exterior facets and return ``(ds, facet_tags)``."""

    facet_tags = mark_boundary_facets(domain, marker, tag)
    return boundary_measure(domain, facet_tags), facet_tags


def _axis_id(axis: str | int, gdim: int) -> int:
    if isinstance(axis, str):
        names = {"x": 0, "y": 1, "z": 2}
        key = axis.lower()
        if key not in names:
            raise ValueError("axis must be 'x', 'y', 'z', or an integer.")
        axis_id = names[key]
    else:
        axis_id = int(axis)
    if axis_id < 0 or axis_id >= int(gdim):
        raise ValueError(f"axis {axis!r} is outside geometric dimension {gdim}.")
    return axis_id


def _axis_name(axis_id: int) -> str:
    return ("x", "y", "z")[axis_id] if axis_id < 3 else f"axis{axis_id}"


def _coordinate_tolerance(domain, axis: int, value: float) -> float:
    """Default for one axis, independent of other offsets and padded coordinates."""
    points = domain.geometry.x[:, axis:axis + 1]
    lower, upper = _mpi_collectives.coordinate_bounds(domain.comm, points)
    span = float(upper[0] - lower[0])
    if not np.isfinite(span):
        raise ValueError("Cannot select a plane on an empty or non-finite coordinate axis.")
    # Keep the historic absolute floor for small parts, but never let it
    # swallow a microscopic part. Allow one representable step at large offsets.
    geometric = min(max(1., span) * 1.e-12, span * 1.e-6) if span else 1.e-12
    return max(geometric, abs(float(np.spacing(value))))


def _single_cell_partition(comm, parts, types, cells):
    """A single cell has no dual edges to partition and no ghost neighbours."""
    from dolfinx import graph

    count = cells.num_nodes if hasattr(cells, "num_nodes") else int(any(a.size for a in cells))
    owners = graph.adjacencylist(np.zeros((count, 1), dtype=np.int32))
    return getattr(owners, "_cpp_object", owners)


def from_arrays(*, cells, coordinates, coordinate_element=None, cell_type=None,
                geometry_degree=1, comm=None, partitioner=None, ghost_mode=None):
    """Create a DOLFINx mesh through explicit topology/geometry keywords.

    Coordinates and cell connectivity follow DOLFINx conventions, including
    global geometry indices in distributed input. Pass an explicit
    coordinate element or declare cell_type and geometry_degree (1 or 2;
    the 3D prism and pyramid shortcuts only support degree 1).
    Connectivity always uses Basix ordering; no VTK reordering is inferred.
    Return the ordinary DOLFINx mesh used by AgentFEM's field/region workflow.

    For distributed manifold meshes, ghost_mode="shared_facet" includes
    neighbouring cells across process boundaries. Use it when integrating
    over the exterior of distributed line meshes. Omitting ghost_mode keeps
    the backend default; a custom partitioner controls its own ghosting.
    With one global cell and no custom partitioner, rank zero owns the cell.
    """
    selected_comm = MPI.COMM_WORLD if comm is None else comm
    error = None
    try:
        if ghost_mode is not None:
            if partitioner is not None:
                raise ValueError("Choose either ghost_mode or a custom partitioner.")
            if not isinstance(ghost_mode, str) or ghost_mode not in ("none", "shared_facet"):
                raise ValueError("ghost_mode must be 'none' or 'shared_facet'.")
            if selected_comm.size > 1:
                partitioner = mesh.create_cell_partitioner(getattr(mesh.GhostMode, ghost_mode), 2)
        topology = np.asarray(cells)
        points = np.asarray(coordinates)
        if topology.ndim != 2 or topology.dtype.kind not in "iu":
            raise ValueError("cells must be a two-dimensional integer connectivity array.")
        if topology.size and (np.any(topology < 0) or np.any(topology > np.iinfo(np.int64).max)):
            raise ValueError("cells contains negative or out-of-range global vertex indices.")
        if points.ndim != 2 or not 1 <= points.shape[1] <= 3:
            raise ValueError("coordinates must have shape (number_of_points, dimension), dimension 1 to 3.")
        if points.dtype.kind not in "iuf" or not np.all(np.isfinite(points)):
            raise ValueError("coordinates must contain finite real numeric values.")
        if points.dtype.kind in "iu":
            points = points.astype(np.float64)
        if points.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("coordinates must use float32 or float64 precision.")
        if coordinate_element is not None and cell_type is not None:
            raise ValueError("Specify coordinate_element or cell_type, not both.")
        if coordinate_element is None:
            import basix
            import basix.ufl
            if cell_type in {"prism", "pyramid"}:
                if geometry_degree != 1 or points.shape[1] != 3:
                    raise ValueError("Prism and pyramid shortcuts require linear geometry in 3D.")
            elif cell_type not in {"interval", "triangle", "quadrilateral", "tetrahedron", "hexahedron"}:
                raise ValueError("Specify a supported cell_type or an explicit coordinate_element.")
            if isinstance(geometry_degree, bool) or geometry_degree not in (1, 2):
                raise ValueError("geometry_degree must be 1 or 2 for the cell_type shortcut.")
            # DOLFINx rectangle/box use GLL-warped geometry. For linear
            # bulk cells both variants are exactly the same vertex basis.
            # Reuse those installed kernels without aliasing arbitrary UFL
            # signatures or changing user-supplied/high-order coordinate maps.
            from dolfinx import has_petsc
            variant = basix.LagrangeVariant.equispaced
            if (not has_petsc and geometry_degree == 1 and points.shape[1] in (2, 3)
                    and len(basix.topology(basix.CellType[cell_type])) - 1 == points.shape[1]):
                variant = basix.LagrangeVariant.gll_warped
            element = basix.ufl.element("Lagrange", cell_type, int(geometry_degree),
                                       shape=(points.shape[1],), lagrange_variant=variant)
            expected = element.dim // points.shape[1]
            if topology.shape[1] != expected:
                raise ValueError("Cell connectivity width does not match the coordinate element.")
            coordinate_element = ufl.Mesh(element)
    except (TypeError, ValueError) as exc:
        error = str(exc)
    # Fail collectively before entering collective DOLFINx mesh construction.
    reports = _mpi_collectives.object_allgather(
        selected_comm, (error, str(ghost_mode), 0 if error else len(topology))
    )
    errors = [item[0] for item in reports]
    if any(message is not None for message in errors):
        detail = "; ".join(f"rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None)
        raise ValueError(f"mesh.from_arrays: {detail}")
    if len({item[1] for item in reports}) != 1:
        raise ValueError("mesh.from_arrays: ghost_mode differs across MPI ranks.")
    # Some graph partitioners fail on one rank and hang its peers for a
    # graph with no adjacency. Keep any explicit partitioner authoritative.
    if (selected_comm.size > 1 and (partitioner is None or ghost_mode is not None)
            and sum(item[2] for item in reports) == 1):
        partitioner = _single_cell_partition
    return mesh.create_mesh(comm=selected_comm,
                            cells=np.ascontiguousarray(topology, dtype=np.int64),
                            e=coordinate_element,
                            x=np.ascontiguousarray(points),
                            partitioner=partitioner)

from .imperfection import apply_mode_imperfection, GeometryImperfection


def nodal_selection(**kwargs):
    """Select unique physical nodes by source labels or exact coordinates."""
    from .._nodal import nodal_selection as select
    return select(**kwargs)


def split_tetrahedral_seam(*args, **kwargs):
    """Split a complete matching Tet4/Tet10 interface without a finite gap."""
    from .tet_seam import split_tetrahedral_seam as split
    return split(*args, **kwargs)
