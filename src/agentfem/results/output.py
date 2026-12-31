# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Declarative field output and compact ParaView-ready time series."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from types import SimpleNamespace
import json
import warnings
import xml.etree.ElementTree as ET

import numpy as np
from dolfinx import fem, plot
from dolfinx.io import XDMFFile
import h5py

from ._field_metadata import element_degree as _element_degree
from .field_catalog import resolve_field_variables
from .finite_strain import accepted_finite_strain_cell_fields, finite_strain_cell_fields


@dataclass(frozen=True)
class FieldOutputArtifacts:
    """Files and final live fields produced by one output plan."""

    reference_xdmf: Path | None
    unified_xdmf: Path | None
    deformed_pvd: Path | None
    deformed_frames: tuple[Path, ...]
    final_fields: tuple[object, ...]


@dataclass(frozen=True)
class ResultFieldArtifacts:
    """One completed-result field dataset and its explicit layout contract."""

    xdmf: Path
    hdf5: Path | None
    paraview: Path | None
    backend: str
    layout: str
    geometry: str
    warp_field: str | None
    field_names: tuple[str, ...]
    omitted_fields: tuple[str, ...] = ()
    warp_field_semantic: str | None = None
    physical_components: int | None = None
    stored_components: int | None = None
    geometry_dimension: int = 3
    physical_model_dimension: int = 3
    warp_compatible: bool = False
    _field_aliases: dict[str, str] = dc_field(default_factory=dict, init=False, repr=False, hash=False)

    def summary(self) -> dict[str, object]:
        visualization = self.paraview if self.paraview is not None else self.xdmf
        aliases = self._field_aliases.copy()
        if self.warp_field is not None and self.warp_field_semantic is not None:
            aliases[self.warp_field_semantic] = self.warp_field
        summary = {
            "status": "completed",
            "backend": self.backend,
            "layout": self.layout,
            "geometry": self.geometry,
            "scientific_artifact": str(self.xdmf),
            "scientific_xdmf_layout": (
                "collective_grid_per_field"
                if self.paraview is not None
                else "single_uniform_grid"
            ),
            "recommended_visualization_artifact": str(visualization),
            "visualization_geometry_datasets_per_time": 1,
            "visualization_requires_extract_block": False,
            "warp_field": self.warp_field,
            "warp_field_semantic": self.warp_field_semantic,
            "physical_components": self.physical_components,
            "stored_components": self.stored_components,
            "geometry_dimension": self.geometry_dimension,
            "physical_model_dimension": self.physical_model_dimension,
            "warp_compatible": self.warp_compatible,
            "field_aliases": aliases,
        }
        if self.paraview is not None:
            summary["paraview"] = str(self.paraview)
        return summary


@dataclass(frozen=True)
class FieldOutput:
    """What fields to save, how often, and in which configuration."""

    variables: tuple[str, ...] = ("U", "S", "E", "MISES")
    every: int | str | None = None
    intervals: int | None = None
    configuration: str = "both"
    deformation_scale: float = 1.0
    backend: str = "xdmf"

    def __post_init__(self) -> None:
        every = self.every
        if isinstance(every, str):
            normalized_every = every.lower().replace("-", "_").strip()
            if normalized_every not in {"increment", "every_increment"}:
                raise ValueError(
                    "FieldOutput.every must be a positive integer or 'increment'."
                )
            every = 1
        if every is None and self.intervals is None:
            every = 1
        if every is not None and int(every) <= 0:
            raise ValueError("FieldOutput.every must be positive.")
        if self.intervals is not None and int(self.intervals) <= 0:
            raise ValueError("FieldOutput.intervals must be positive.")
        if every is not None and self.intervals is not None:
            from ..validation import ValidationReport, issue
            ValidationReport.from_issues((issue("AFM-OUTPUT-SCHEDULE", "output.field",
                "Choose output every n increments or evenly spaced intervals, not both.",
                hint="Keep either every or intervals; this changes field retention, not solver increments or checkpoint cadence.",
                conflicting_options=["every", "intervals"]),), scope="output_validation").raise_if_errors()
        configuration = self.configuration.lower().replace("-", "_")
        if configuration not in {"reference", "deformed", "both"}:
            raise ValueError(
                "FieldOutput.configuration must be reference, deformed, or both."
            )
        if not np.isfinite(self.deformation_scale):
            raise ValueError("FieldOutput.deformation_scale must be finite.")
        backend = self.backend.lower().replace("-", "_")
        if backend not in {"xdmf", "pvd", "both"}:
            raise ValueError("FieldOutput.backend must be xdmf, pvd, or both.")
        resolve_field_variables(self.variables, finite_strain=True)
        object.__setattr__(self, "every", None if every is None else int(every))
        object.__setattr__(
            self,
            "intervals",
            None if self.intervals is None else int(self.intervals),
        )
        object.__setattr__(self, "configuration", configuration)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(
            self,
            "variables",
            tuple(str(value).upper() for value in self.variables),
        )

    def required_factors(self) -> tuple[float, ...]:
        """Return exact normalized output marks for interval-based output."""

        if self.intervals is None:
            return ()
        return tuple(index / self.intervals for index in range(1, self.intervals + 1))

    def write_finite_strain(
        self,
        directory,
        *,
        domain,
        snapshots,
        material,
        field_recovery=None,
        basename: str = "results",
    ) -> FieldOutputArtifacts:
        """Write a unified XDMF/HDF5 series and/or a legacy PVD series.

        A nonlinear provider may supply ``field_recovery`` when its physical
        result variables are not continuum stress/strain fields. The output
        lifecycle remains shared; only the provider-owned constitutive
        recovery changes.
        """

        selected = tuple(snapshots)
        if not selected:
            raise ValueError("FieldOutput requires at least one saved snapshot.")
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        variables = resolve_field_variables(self.variables, finite_strain=True)
        cell_variables = tuple(
            variable.key for variable in variables if variable.key != "U"
        )
        per_frame_fields = []
        for snapshot in selected:
            if field_recovery is None:
                fields = accepted_finite_strain_cell_fields(
                    snapshot,
                    variables=cell_variables,
                )
                if fields is None:
                    fields = finite_strain_cell_fields(
                        snapshot.solution,
                        material,
                        variables=cell_variables,
                        pressure=getattr(snapshot, "fields", {}).get("PRESSURE"),
                    )
            else:
                fields = tuple(
                    field_recovery(snapshot, variables=cell_variables)
                )
            per_frame_fields.append(fields)

        reference_xdmf = None
        unified_xdmf = None
        if self.backend in {"xdmf", "both"}:
            if domain.comm.size > 1:
                reference_xdmf = write_parallel_xdmf_series(
                    output / f"{basename}_parallel.xdmf",
                    selected,
                    per_frame_fields,
                )
            else:
                unified_xdmf = output / f"{basename}.xdmf"
                geometry_scale = (
                    0.0 if self.configuration == "reference" else self.deformation_scale
                )
                unified_xdmf = write_unified_xdmf_series(
                    unified_xdmf,
                    selected,
                    per_frame_fields,
                    deformation_scale=geometry_scale,
                    store_reference_geometry=True,
                )

        pvd_path = None
        frame_paths = ()
        if domain.comm.size > 1 and self.backend in {"xdmf", "both"}:
            pvd_path = write_parallel_vtk_series(
                output / f"{basename}.pvd",
                selected,
                per_frame_fields,
            )
        if self.backend in {"pvd", "both"}:
            if domain.comm.size > 1:
                if pvd_path is None:
                    pvd_path = write_parallel_vtk_series(
                        output / f"{basename}.pvd",
                        selected,
                        per_frame_fields,
                    )
            else:
                pvd_path, frame_paths = write_deformed_vtk_series(
                    output / f"{basename}_deformed.pvd",
                    selected,
                    per_frame_fields,
                    deformation_scale=self.deformation_scale,
                )
        return FieldOutputArtifacts(
            reference_xdmf,
            unified_xdmf,
            pvd_path,
            frame_paths,
            tuple(per_frame_fields[-1]),
        )

    def summary(self) -> dict[str, object]:
        return {
            "kind": "field_output",
            "variables": self.variables,
            "every": self.every,
            "intervals": self.intervals,
            "configuration": self.configuration,
            "deformation_scale": self.deformation_scale,
            "backend": self.backend,
            "finite_strain_aliases": {"E": "LE"},
        }


def write_parallel_vtk_series(path, snapshots, fields_by_frame) -> Path:
    """Write collective single-dataset ParaView frames under MPI.

    The mesh remains in the reference configuration and ``U`` is a point-data
    vector on the same dataset as every DG0 cell field. ParaView can therefore
    apply one Warp By Vector filter without retaining unwarped duplicate
    blocks. The PVD/PVTU/VTU family is intentionally a presentation backend,
    not compact checkpoint storage.
    """

    from .. import io as io_api

    selected_snapshots = tuple(snapshots)
    selected_fields = tuple(tuple(frame) for frame in fields_by_frame)
    if not selected_snapshots or len(selected_snapshots) != len(selected_fields):
        raise ValueError(
            "Parallel VTK output requires one field collection per snapshot."
        )
    output = Path(path)
    domain = selected_snapshots[0].solution.function_space.mesh
    with io_api.ParaViewTimeSeries(output, domain) as writer:
        for snapshot, frame_fields in zip(selected_snapshots, selected_fields):
            writer.write_fields(
                float(snapshot.load_factor),
                snapshot.solution,
                *frame_fields,
            )
    return output


def field_output(
    *variables,
    every: int | str | None = None,
    intervals: int | None = None,
    configuration: str = "deformed",
    deformation_scale: float = 1.0,
    backend: str = "xdmf",
) -> FieldOutput:
    """Create a concise, inspectable field-output request."""

    return FieldOutput(
        variables=tuple(variables) if variables else FieldOutput().variables,
        every=every,
        intervals=intervals,
        configuration=configuration,
        deformation_scale=deformation_scale,
        backend=backend,
    )


def write_parallel_xdmf_series(
    xdmf_path,
    snapshots,
    cell_fields,
) -> Path:
    """Collectively write reference-configuration MPI field histories.

    DOLFINx owns the distributed topology, HDF5 layout, and collective I/O.
    Directly deformed geometry remains a serial presentation product; the
    displacement field in this scientific file can be warped in ParaView.
    """

    selected = tuple(snapshots)
    fields_by_frame = tuple(cell_fields)
    if not selected or len(selected) != len(fields_by_frame):
        raise ValueError(
            "Parallel XDMF requires equal non-empty snapshot and field frames."
        )
    domain = selected[0].solution.function_space.mesh
    xdmf = Path(xdmf_path)
    if domain.comm.rank == 0:
        xdmf.parent.mkdir(parents=True, exist_ok=True)
    domain.comm.barrier()
    with XDMFFile(domain.comm, xdmf, "w") as writer:
        writer.write_mesh(domain)
        for snapshot, fields in zip(selected, fields_by_frame):
            time = float(snapshot.load_factor)
            writer.write_function(snapshot.solution, time)
            for field in fields:
                writer.write_function(field, time)
    return xdmf


def _unified_vtk_mesh(primary):
    """Return point topology, including cells omitted by DOLFINx plotting.

    DOLFINx 0.11 can read, partition and assemble a linear prism, but its
    ``plot.vtk_mesh`` lookup does not include that VTK cell code.  The unified
    XDMF writer does not need VTK interpolation in the special case where the
    primary Lagrange dofs coincide one-for-one with the coordinate nodes.  Use
    the geometry connectivity only under that explicit contract; higher-order
    or otherwise nonmatching spaces continue to fail rather than being
    silently sampled incorrectly.
    """

    from ..elements.tet15_mass import is_tet15_space, visualization_mesh
    if is_tet15_space(primary.function_space):
        return visualization_mesh(primary.function_space)
    space = primary.function_space
    if space.mesh.topology.cell_name() == "quadrilateral" and space.ufl_element().family_name == "custom":
        from ..elements._quad8 import quad8_displacement_element, quad8_scalar_element

        if space.ufl_element() in (quad8_scalar_element(), quad8_displacement_element()):
            # VTK_QUADRATIC_QUAD: loop around the corners, then the same
            # four edges. Basix numbers vertices and edges by entity.
            dofs = np.asarray(space.dofmap.list)
            topology = np.empty((len(dofs), 9), dtype=dofs.dtype)
            topology[:, 0] = 8
            topology[:, 1:] = dofs[:, [0, 1, 3, 2, 4, 6, 7, 5]]
            return (topology.ravel(), np.full(len(dofs), 23, dtype=np.uint8),
                    space.tabulate_dof_coordinates())
    try:
        return plot.vtk_mesh(primary.function_space)
    except KeyError as exc:
        domain = primary.function_space.mesh
        cell_name = domain.topology.cell_type.name
        if cell_name != "prism":
            raise
        vtk_code = 13
        coordinates = np.asarray(domain.geometry.x)
        dof_coordinates = np.asarray(
            primary.function_space.tabulate_dof_coordinates()
        )
        scale = max(1.0, float(np.max(np.abs(coordinates), initial=0.0)))
        if (
            dof_coordinates.shape != coordinates.shape
            or not np.allclose(
                dof_coordinates,
                coordinates,
                rtol=0.0,
                atol=1.0e-12 * scale,
            )
        ):
            raise RuntimeError(
                "Unified XDMF cannot derive point topology for "
                f"{cell_name!r}: the primary field dofs do not coincide "
                "with the geometry nodes."
            ) from exc
        geometry_dofmaps = getattr(domain.geometry, "dofmaps", None)
        geometry_dofmap = (
            geometry_dofmaps[0]
            if geometry_dofmaps is not None
            else domain.geometry.dofmap
        )
        owned_cells = domain.topology.index_map(domain.topology.dim).size_local
        connectivity = np.asarray(geometry_dofmap[:owned_cells], dtype=np.int64)
        nodes_per_cell = int(connectivity.shape[1])
        topology = np.column_stack(
            (
                np.full(owned_cells, nodes_per_cell, dtype=np.int64),
                connectivity,
            )
        ).reshape(-1)
        cell_types = np.full(owned_cells, vtk_code, dtype=np.uint8)
        return topology, cell_types, coordinates


def _frame_fields(fields, geometry_displacement=None):
    """Choose the nodal layout independently of the requested attributes."""
    from ..fields import _warp_role, unwrap

    fields = tuple(map(unwrap, fields))
    marked = [i for i, field in enumerate(fields) if _warp_role(field) is True]
    if len(marked) > 1:
        raise ValueError("Choose just one displacement for the display geometry.")
    if geometry_displacement is not None:
        source = unwrap(geometry_displacement)
        if (_warp_role(source) is not True
                or tuple(source.ufl_shape) != (source.function_space.mesh.geometry.dim,)):
            raise ValueError("Display geometry requires a displacement field of the mesh dimension.")
        if not marked:
            return source, fields, True
        if fields[marked[0]] is not source:
            raise ValueError("Saved and geometry displacement must be the same field.")
    index = marked[0] if marked else 0
    return fields[index], fields[:index] + fields[index + 1:], False


class UnifiedXDMFTimeSeries:
    """Incremental single-grid XDMF/HDF5 writer for serial result histories.

    Every accepted frame is one XDMF ``Uniform`` grid carrying the selected
    point/cell attributes. Unlike repeated
    DOLFINx ``write_function`` calls, this layout opens in ParaView as one
    geometry per time value and therefore needs no ``Extract Block`` step.
    """

    def __init__(
        self,
        path,
        *,
        deformation_scale: float = 0.0,
        store_reference_geometry: bool = True,
        compression: int = 4,
        primary_name: str | None = None,
        primary_semantic_name: str | None = None,
        component_names=None,
    ) -> None:
        self.path = Path(path)
        self.h5_path = self.path.with_suffix(".h5")
        self.partial_path = self.path.with_name(f"{self.path.stem}.partial{self.path.suffix}")
        self._partial_owned = False
        self.deformation_scale = float(deformation_scale)
        if not np.isfinite(self.deformation_scale):
            raise ValueError("Output deformation scale must be finite.")
        self.store_reference_geometry = bool(store_reference_geometry)
        self.compression = int(compression)
        self.primary_name = primary_name
        self.primary_semantic_name = primary_semantic_name
        from ._components import component_declarations
        self._component_names = component_declarations(component_names)
        self._h5 = None
        self._root = None
        self._temporal = None
        self._frame_count = 0
        self._published = False
        self._field_contract = None
        self._last_time = None
        self._write_failed = False
        self._closed = False
        self._close_error = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Output writer is closed; use a new writer and artifact.")

    def __enter__(self):
        self._require_open()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.partial_path.exists():
            raise FileExistsError("A partial output index exists; use a fresh result path.")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._closed:
            if self._close_error is not None:
                raise RuntimeError("Output writer close failed; artifact remains incomplete.") from self._close_error
            return False
        # A completed or interrupted writer cannot be revived. In particular,
        # opening its HDF5 path again in write mode would truncate prior frames.
        self._closed = True
        try:
            return self._close(exc_type)
        except BaseException as error:
            self._close_error = error
            raise

    def _close(self, exc_type):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
        if exc_type is None and self._write_failed:
            raise RuntimeError("Output storage failed; incomplete artifact was not published.")
        if exc_type is None:
            if self._frame_count == 0:
                raise ValueError("UnifiedXDMFTimeSeries wrote no result frames.")
            self._publish_index(self.path, partial=False)
            self._published = True
            if self._partial_owned:
                self.partial_path.unlink(missing_ok=True)
                self._partial_owned = False
        return False

    def attach_to(self,result,*,units=None,processing=None):
        """Attach a successfully closed series without rereading its heavy data.

        Names, associations and frame coordinates come from the actual output.
        Supply units and recovery information only where known.
        """
        if not self._published or self._close_error is not None:
            raise ValueError("Close the complete field series before attaching it to a result.")
        units,processing = dict(units or {}),dict(processing or {})
        names = {entry[0] for entry in self._field_contract}
        if (units.keys() | processing.keys())-names:
            raise ValueError("Field metadata must refer to fields written in this series.")
        artifacts = self._series_artifacts()
        if names & result.fields.keys() or artifacts.keys() & result.artifacts.keys():
            raise ValueError("A field or primary field artifact is already registered in this result.")
        times = [float(grid.find("Time").get("Value")) for grid in self._temporal.findall("Grid")]
        info = dict(frame_times=times,frame_count=len(times),
                    geometry="reference" if self._effective_scale==0. else "deformed")
        for name, location, shape in self._saved_fields():
            result.add_field(name,unit=units.get(name),location=location,
                             artifact=self.path.name,processing=processing.get(name),
                             artifact_value_shape=shape)
        for name,path in artifacts.items():
            result.add_artifact(name,path)
        result.metadata.setdefault("visualization",{}).update(primary_artifact="fields_xdmf")
        result.metadata.setdefault("field_output",{}).update(info)
        return result

    def _saved_fields(self):
        """Use physical shapes, not the padded arrays written for display."""
        if not self._published or self._close_error is not None:
            raise ValueError("Only a successfully closed series describes saved fields.")
        return tuple((name, "nodes" if center == "Node" else "cells", shape)
                     for name, center, _, shape in self._field_contract)

    def _series_artifacts(self):
        return {"fields_xdmf":self.path,"fields_hdf5":self.h5_path}

    def _publish_index(self, path: Path, *, partial: bool) -> None:
        from ..checkpointing import atomic_write_text

        root = deepcopy(self._root)
        if partial:
            ET.SubElement(root.find("Domain"), "Information",
                          Name="agentfem_output_status", Value="incomplete")
        ET.indent(root, space="  ")
        atomic_write_text(path, ET.tostring(root, encoding="unicode", xml_declaration=True))

    def _initialize(self, primary, *, geometry_only=False) -> None:
        domain = primary.function_space.mesh
        from ..elements._composite_tet_dolfinx import is_composite_space
        if is_composite_space(primary.function_space):
            raise ValueError("Composite Tet10 requires Step output or results.write_result_fields for its piecewise interpolation.")
        if domain.comm.size != 1:
            raise NotImplementedError(
                "Unified compressed XDMF is a serial writer. Under MPI use "
                "ParaViewTimeSeries, which keeps one dataset per saved time."
            )
        from ._tensor_grid import tensor_display_mesh
        from ..elements.tet15_mass import is_tet15_space
        space = primary.function_space
        is_tet15 = is_tet15_space(space)
        subdivided = None if is_tet15 else tensor_display_mesh(space)
        self._visualization_parent_cells = None
        if subdivided is not None:
            (topology, cell_types, coordinates), self._visualization_parent_cells = subdivided
            self._source_element = f"{domain.topology.cell_type.name}_P{_element_degree(space)}"
            self._display_interpolation = "linear subcells through native nodes; cell fields retain parent values"
        else:
            topology, cell_types, coordinates = _unified_vtk_mesh(primary)
            if is_tet15:
                self._visualization_parent_cells = np.repeat(np.arange(len(space.dofmap.list)),24)
                self._source_element = "tet15_mass_lumped_P2_face_interior_bubbles"
                self._display_interpolation = "24 linear sub-tetrahedra; all native nodal values retained"
        nodes_per_cell = int(topology[0])
        connectivity = np.asarray(topology).reshape(-1, nodes_per_cell + 1)[:, 1:]
        unique_cell_types = np.unique(cell_types)
        if unique_cell_types.size != 1:
            raise ValueError("Unified XDMF currently requires one VTK cell type.")
        primary_shape = tuple(getattr(primary, "ufl_shape", ()))
        if len(primary_shape) > 1:
            raise NotImplementedError(
                "Unified XDMF primary fields support scalar or vector fields."
            )
        vector_primary = len(primary_shape) == 1
        from ..fields import _warp_role, _warp_vector
        self._geometry_only = geometry_only
        self._source_name = primary.name
        self._source_role = _warp_role(primary)
        self._warp_primary = _warp_vector(primary) and not geometry_only
        if vector_primary and self._source_role is False and self.deformation_scale:
            raise ValueError("Cannot deform geometry with a non-displacement vector field.")
        primary_name = self.primary_name or (
            "U" if self._warp_primary else str(getattr(primary, "name", "Primary"))
        )
        primary_semantic_name = self.primary_semantic_name or (
            "Displacement" if self._warp_primary else primary_name
        )
        topology_type = _xdmf_topology_type(
            domain.topology.cell_type.name,
            nodes_per_cell,
        )
        effective_scale = self.deformation_scale if vector_primary else 0.0

        self._connectivity = connectivity
        self._reference_coordinates = coordinates
        self._topology_type = topology_type
        self._vtk_cell_type = int(unique_cell_types[0])
        self._primary_semantic_name = primary_semantic_name
        self._nodes_per_cell = nodes_per_cell
        self._cell_count = len(cell_types)
        self._point_count = coordinates.shape[0]
        self._geometry_dimension = int(coordinates.shape[1])
        self._physical_model_dimension = int(domain.geometry.dim)
        self._primary_shape = primary_shape
        self._primary_name = primary_name
        self._vector_primary = vector_primary
        self._effective_scale = effective_scale
        self._primary_space = primary.function_space
        self._mesh_coordinates = domain.geometry.x.copy()
        self._h5_options = {
            "compression": "gzip",
            "compression_opts": self.compression,
            "shuffle": True,
        }

        self._root = ET.Element("Xdmf", Version="3.0")
        xml_domain = ET.SubElement(self._root, "Domain")
        if self._visualization_parent_cells is not None:
            ET.SubElement(xml_domain,"Information",Name="solver_element",Value="tet15_mass_lumped" if is_tet15 else self._source_element)
            ET.SubElement(xml_domain,"Information",Name="visualization_interpolation",Value=self._display_interpolation)
        self._temporal = ET.SubElement(
            xml_domain,
            "Grid",
            Name="Results",
            GridType="Collection",
            CollectionType="Temporal",
        )
    def _open_storage(self) -> None:
        if self.partial_path.exists():
            raise FileExistsError("A partial output index exists; use a fresh result path.")
        self._h5 = h5py.File(self.h5_path, "w")
        self._h5.attrs["agentfem_schema"] = "agentfem.unified-xdmf"
        self._h5.attrs["schema_version"] = "0.1.0"
        if self._component_names:
            self._h5.attrs["agentfem_component_names"] = json.dumps(self._component_names, ensure_ascii=False)
        self._h5.attrs["deformation_scale"] = self._effective_scale
        self._h5.attrs["vtk_cell_type"] = self._vtk_cell_type
        self._h5.attrs["xdmf_topology_type"] = self._topology_type
        self._h5.attrs["nodes_per_cell"] = self._nodes_per_cell
        self._h5.attrs["point_count"] = self._point_count
        self._h5.attrs["cell_count"] = self._cell_count
        self._h5.attrs["primary_field"] = self._primary_name
        self._h5.attrs["primary_semantic_name"] = self._primary_semantic_name
        self._h5.attrs["geometry_dimension"] = self._geometry_dimension
        self._h5.attrs["physical_model_dimension"] = self._physical_model_dimension
        physical, stored = self._saved_primary_components
        self._h5.attrs["primary_physical_components"] = physical
        self._h5.attrs["primary_storage_components"] = stored
        self._h5.attrs["warp_compatible"] = bool(self._warp_primary)
        self._h5.attrs["geometry_mode"] = (
            "deformed" if self._effective_scale != 0.0 else "reference"
        )
        mesh_group = self._h5.create_group("Mesh")
        mesh_group.create_dataset("Topology", data=self._connectivity, **self._h5_options)
        if self._visualization_parent_cells is not None:
            self._h5.attrs["solver_element"] = self._source_element
            self._h5.attrs["visualization_interpolation"] = self._display_interpolation
            mesh_group.create_dataset("SourceCellDofs",data=np.asarray(self._primary_space.dofmap.list))
            mesh_group.create_dataset("VisualizationParentCell",data=self._visualization_parent_cells)
        if self.store_reference_geometry:
            mesh_group.create_dataset(
                "ReferenceGeometry", data=self._reference_coordinates, **self._h5_options
            )

    def _write_frame_attributes(self, group, attributes, component_metadata):
        groups = {"Node": group.create_group("Point"), "Cell": group.create_group("Cell")}
        for name, center, values in attributes:
            dataset = groups[center].create_dataset(name, data=values, **self._h5_options)
            if name in component_metadata:
                physical, stored = component_metadata[name]
                dataset.attrs["physical_components"] = physical
                dataset.attrs["stored_components"] = stored
            if name == self._primary_name and len(np.shape(values)) == 2:
                dataset.attrs["semantic_name"] = self._primary_semantic_name

    def _store_frame(self, frame_name, time, geometry, attributes, component_metadata):
        if self._h5 is None:
            self._open_storage()
        group = self._h5.create_group(f"Frames/{frame_name}")
        group.attrs["load_factor"] = time
        group.attrs["coordinate"] = time
        if self._effective_scale == 0 and self._frame_count:
            group["Geometry"] = self._h5["Frames/0000/Geometry"]
        elif self._effective_scale == 0 and self.store_reference_geometry:
            group["Geometry"] = self._h5["Mesh/ReferenceGeometry"]
        else:
            group.create_dataset("Geometry", data=geometry, **self._h5_options)
        self._write_frame_attributes(group, attributes, component_metadata)
        # Bounded protection for exits between writes, not SWMR or checkpointing.
        self._h5.flush()
        return (self.h5_path.name, self.h5_path.name,
                f"{self.h5_path.name}:/Frames/{frame_name}/Geometry")

    def _publish_frame_index(self):
        self._publish_index(self.partial_path, partial=True)
        self._partial_owned = True

    def write_fields(self, time: float, *fields, geometry_displacement=None) -> None:
        """Append one frame with coordinates X + deformation_scale * U.

        A declared displacement can appear anywhere in the fields. Supply
        geometry_displacement=U to move the grid without saving U or UMAG.
        Otherwise unmarked inputs retain the legacy primary-first convention.
        """
        from ..fields import _warp_role

        self._require_open()
        if not fields:
            raise ValueError("UnifiedXDMFTimeSeries requires at least one field.")
        if self._write_failed:
            raise RuntimeError("Output writer failed during storage; start a new artifact.")
        time = float(time)
        if not np.isfinite(time) or (self._last_time is not None and time <= self._last_time):
            raise ValueError("Output frame times must be finite and strictly increasing.")
        if self.primary_name or self.primary_semantic_name:
            if geometry_displacement is not None:
                raise ValueError("Use the saved field names with separate geometry.")
            primary, *auxiliary = fields
            geometry_only = False
        else:
            primary, auxiliary, geometry_only = _frame_fields(fields, geometry_displacement)
        # Broken nodal fields have distinct vertices on either side of a
        # joint. Only a cell constant lacks a nodal grid of its own.
        if (self._root is None and _element_degree(primary.function_space) == 0
                and _is_discontinuous(primary)):
            raise ValueError("Cell-only output requires a nodal geometry_displacement.")
        domain = primary.function_space.mesh
        if any((item.field if hasattr(item, "field") else item).function_space.mesh
               is not domain for item in auxiliary):
            raise ValueError("Single-grid XDMF fields must belong to the same mesh.")
        if self._root is not None and domain is not self._mesh:
            raise ValueError("Single-grid XDMF mesh changed between frames.")
        if self._root is None:
            self._mesh = domain
            self._initialize(primary, geometry_only=geometry_only)
        if tuple(getattr(primary, "ufl_shape", ())) != self._primary_shape:
            raise ValueError("Unified XDMF primary-field shape changed between frames.")
        if (geometry_only != self._geometry_only or primary.name != self._source_name
                or _warp_role(primary) != self._source_role):
            raise ValueError("Output primary field name or displacement role changed between frames.")
        if primary.function_space != self._primary_space:
            # Mixed-field snapshots may reconstruct an equivalent collapsed
            # space. Object identity is not a scientific layout contract, but
            # equal coefficient counts alone are insufficient as well.
            previous = self._primary_space
            current = primary.function_space
            if (current.ufl_element() != previous.ufl_element()
                    or current.dofmap.bs != previous.dofmap.bs
                    or current.dofmap.index_map_bs != previous.dofmap.index_map_bs
                    or not np.array_equal(current.dofmap.list, previous.dofmap.list)):
                raise ValueError("Output primary function space layout changed between frames.")
        if not np.array_equal(domain.geometry.x, self._mesh_coordinates):
            raise ValueError("Output reference mesh moved; use explicit deformation output.")

        value_size = int(np.prod(self._primary_shape)) if self._primary_shape else 1
        primary_values = np.asarray(primary.x.array).reshape(-1, value_size)
        if np.iscomplexobj(primary_values) or not np.isfinite(primary_values).all():
            raise ValueError("Output primary field must contain finite real values.")
        if primary_values.shape[0] != self._point_count:
            raise ValueError("Unified XDMF primary-field dofs must match mesh points.")
        displacement = np.zeros_like(self._reference_coordinates)
        if self._vector_primary:
            displacement[:, : int(self._primary_shape[0])] = primary_values
        geometry = self._reference_coordinates + self._effective_scale * displacement

        stored_primary = displacement if self._vector_primary else primary_values[:, 0]
        attributes, physical_shapes, component_metadata = [], {}, {}
        if not geometry_only:
            attributes.append((self._primary_name, "Node", stored_primary))
            physical_shapes[self._primary_name] = self._primary_shape
            component_metadata[self._primary_name] = (
                int(self._primary_shape[0]) if self._vector_primary else 1,
                self._geometry_dimension if self._vector_primary else 1)
        if self._warp_primary:
            if self._primary_name == "UMAG":
                raise ValueError("UMAG is reserved for the generated displacement magnitude.")
            magnitude = np.linalg.norm(primary_values, axis=1)
            attributes.append(("UMAG", "Node", magnitude))
            physical_shapes["UMAG"] = ()

        for field in auxiliary:
            name = str(getattr(field, "name", "Field"))
            if name in {item[0] for item in attributes}:
                raise ValueError(f"Duplicate/reserved output field name {name!r}.")
            center, shaped = _unified_field_values(
                field,
                solution_space=primary.function_space,
                point_count=self._point_count,
                cell_count=(self._cell_count if self._visualization_parent_cells is None
                            else len(primary.function_space.dofmap.list)),
            )
            if center == "Cell" and self._visualization_parent_cells is not None:
                shaped = np.asarray(shaped)[self._visualization_parent_cells]
            shaped = _visualization_vector_values(
                shaped,
                field,
                components=self._geometry_dimension,
            )
            field_shape = tuple(getattr(field, "ufl_shape", ()))
            physical_shapes[name] = field_shape
            if len(field_shape) == 1:
                component_metadata[name] = (int(field_shape[0]), int(np.asarray(shaped).shape[-1]))
            from ._xdmf_arrays import visualization_values
            shaped = visualization_values(shaped, field_shape)
            attributes.append((name, center, shaped))

        contract = tuple(
            (name, center, tuple(np.asarray(values).shape[1:]), physical_shapes[name])
            for name, center, values in attributes
        )
        if self._field_contract is not None and contract != self._field_contract:
            raise ValueError(
                "Unified XDMF field names, locations, or shapes changed between frames."
            )
        for name, _, values in attributes:
            if not name or name in {".", ".."} or "/" in name or "\x00" in name:
                raise ValueError(f"Invalid output field name {name!r}.")
            if np.iscomplexobj(values) or not np.isfinite(values).all():
                raise ValueError(f"Output field {name!r} must contain finite real values.")
            if name in self._component_names:
                count = int(np.prod(np.asarray(values).shape[1:]))
                if len(self._component_names[name]) != count:
                    raise ValueError(f"Component-name count does not match output field {name!r}.")
        if set(self._component_names) - {name for name, _, _ in attributes}:
            raise ValueError("Component names refer to a field absent from this output frame.")
        if not np.isfinite(geometry).all():
            raise ValueError("Output coordinates must be finite.")

        # Metadata describes the first saved field, not a layout-only source.
        if self._field_contract is None:
            if geometry_only:
                self._primary_name = self._primary_semantic_name = attributes[0][0]
            _, _, stored, physical = contract[0]
            self._saved_primary_components = int(np.prod(physical)), int(np.prod(stored))

        # Admit the complete frame before touching storage. A rejected schema,
        # time or field cannot poison the next valid frame or publish partial data.
        frame_name = f"{self._frame_count:04d}"
        try:
            mesh_reference, frame_reference, geometry_reference = self._store_frame(
                frame_name, time, geometry, attributes, component_metadata)
        except BaseException:
            self._write_failed = True
            raise

        grid = ET.SubElement(
            self._temporal,
            "Grid",
            Name=f"Frame_{frame_name}",
            GridType="Uniform",
        )
        # Presentation logs may round; a machine-readable time index must
        # round-trip binary64 so distinct accepted stations cannot collapse.
        ET.SubElement(grid, "Time", Value=f"{float(time):.17g}")
        topology_xml = ET.SubElement(
            grid,
            "Topology",
            TopologyType=self._topology_type,
            NumberOfElements=str(self._cell_count),
            NodesPerElement=str(self._nodes_per_cell),
        )
        _data_item(
            topology_xml,
            dimensions=self._connectivity.shape,
            number_type="Int",
            value=f"{mesh_reference}:/Mesh/Topology",
        )
        geometry_xml = ET.SubElement(grid, "Geometry", GeometryType="XYZ")
        _data_item(
            geometry_xml,
            dimensions=geometry.shape,
            value=geometry_reference,
        )
        for name, center, values in attributes:
            group_name = "Point" if center == "Node" else "Cell"
            _attribute(
                grid,
                name,
                center,
                values,
                f"{frame_reference}:/Frames/{frame_name}/{group_name}/{name}",
            )
        try:
            # Only reference a fully written/flushed frame. This small index
            # is explicitly incomplete and must not be used for live reads
            # while the non-SWMR heavy-data writer is active.
            self._publish_frame_index()
        except BaseException:
            self._write_failed = True
            raise
        self._frame_count += 1
        self._last_time = time
        self._field_contract = contract


def write_unified_xdmf_series(
    xdmf_path,
    snapshots,
    cell_fields,
    *,
    deformation_scale: float = 1.0,
    store_reference_geometry: bool = True,
    compression: int = 4,
    primary_name: str | None = None,
    primary_semantic_name: str | None = None,
    component_names=None,
) -> Path:
    """Write one temporal XDMF and one compressed HDF5 heavy-data file.

    Each temporal grid owns its geometry and all point/cell attributes, while
    every frame references one shared topology dataset. A vector primary field
    is interpreted as displacement and may deform the geometry. A scalar
    primary field, such as temperature, is written on the reference geometry.
    Reference coordinates remain in HDF5 for provenance.
    """

    selected = tuple(snapshots)
    fields_by_frame = tuple(cell_fields)
    if not selected or len(selected) != len(fields_by_frame):
        raise ValueError(
            "Unified XDMF requires equal non-empty snapshot and field frames."
        )
    xdmf = Path(xdmf_path)
    with UnifiedXDMFTimeSeries(
        xdmf,
        deformation_scale=deformation_scale,
        store_reference_geometry=store_reference_geometry,
        compression=compression,
        primary_name=primary_name,
        primary_semantic_name=primary_semantic_name,
        component_names=component_names,
    ) as writer:
        for snapshot, fields in zip(selected, fields_by_frame):
            writer.write_fields(
                float(snapshot.load_factor),
                snapshot.solution,
                *tuple(fields),
            )
    return xdmf


def _result_field_aliases(result, pairs, *, warp_semantic, magnitude, comm):
    """Keep declared and saved names unambiguous, including unselected records."""
    declared = {name: name for name in result.fields}
    if comm.size > 1:
        from .._mpi_collectives import object_allgather

        contract = (pairs, warp_semantic, sorted(declared))
        if any(other != contract for other in object_allgather(comm, contract)):
            raise ValueError("MPI output field names differ across ranks.")
    if warp_semantic is not None:
        primary = pairs[0][0]
        if declared.setdefault(warp_semantic, primary) != primary:
            raise ValueError(f"Ambiguous output field alias {warp_semantic!r}.")
    if magnitude and "UMAG" in declared:
        raise ValueError("UMAG is reserved for the generated displacement magnitude.")
    stored = {"UMAG"} if magnitude else set()
    aliases = {}
    for name, saved in pairs:
        if saved in stored:
            raise ValueError(f"Duplicate/reserved output field name {saved!r}.")
        if declared.get(saved, name) != name:
            raise ValueError(f"Output name {saved!r} for {name!r} conflicts with another field.")
        stored.add(saved)
        if saved != name:
            aliases[name] = saved
    return aliases


def write_result_fields(
    result,
    path,
    *,
    time: float = 0.0,
    names=(),
    deformation_scale: float = 0.0,
) -> ResultFieldArtifacts:
    """Write the live, visualization-ready fields of one SimulationResult.

    Integration-point fields remain first-class entries in ``SimulationResult``
    but are not silently presented as ordinary nodal/cell visualization data.
    Their explicitly recovered ``*_CELL`` counterparts are written instead.
    The artifact summary maps declared names to their actual saved names,
    never to a recovery of an omitted field.
    """

    requested = tuple(str(item) for item in names)
    recovered_discontinuous = _discontinuous_visualization_recoveries(result)
    known_names = set(result.fields) | set(recovered_discontinuous.values())
    if requested:
        missing = tuple(name for name in requested if name not in known_names)
        if missing:
            raise KeyError(f"Unknown result fields requested for output: {missing!r}.")
        recovery_sources = {
            source
            for source, recovered in recovered_discontinuous.items()
            if recovered in requested
        }
    else:
        recovery_sources = None
    _recover_discontinuous_visualization_fields(
        result,
        sources=recovery_sources,
    )
    records = tuple(result.fields.values())
    if requested:
        records = tuple(result.fields[name] for name in requested)
    live = tuple(item for item in records if item.field is not None)
    if not live:
        raise ValueError("Result field output requires at least one live field.")
    forbidden = tuple(
        item.name for item in live if item.location == "quadrature_points"
    )
    unrecoverable_as_is = tuple(
        item.name
        for item in live
        if item.name in recovered_discontinuous
    )
    if requested and forbidden:
        raise ValueError(
            "Quadrature fields cannot be written as ordinary XDMF attributes: "
            f"{forbidden!r}. Request their recovered *_CELL fields or use the "
            "quadrature-state export contract."
        )
    if requested and unrecoverable_as_is:
        alternatives = {
            name: recovered_discontinuous[name] for name in unrecoverable_as_is
        }
        raise ValueError(
            "Higher-order discontinuous fields cannot be written as one XDMF "
            f"cell attribute: {unrecoverable_as_is!r}. Request the explicitly "
            f"recovered DG0 cell-average fields instead: {alternatives!r}."
        )
    writable = tuple(
        item
        for item in live
        if item.location != "quadrature_points"
        and item.name not in recovered_discontinuous
    )
    if not writable:
        raise ValueError(
            "No visualization-ready live fields remain after excluding "
            "quadrature-point state."
        )
    primary = next(
        (
            item
            for item in writable
            if item.processing.get("method") == "primary_finite_element_solution"
        ),
        writable[0],
    )
    solution = getattr(primary.field, "value", primary.field)
    # S2 is a subspace of Q2. Sampling the centre for visualization is
    # exact on the reference cell and does not add a solver unknown.
    if (solution.function_space.mesh.topology.cell_name() == "quadrilateral"
            and solution.function_space.ufl_element().family_name == "custom"):
        from ..elements._quad8 import quad8_displacement_element
        from ..io import interpolate_for_xdmf

        if solution.function_space.ufl_element() == quad8_displacement_element():
            solution = interpolate_for_xdmf(solution, degree=2)
    other_fields = tuple(item for item in writable if item is not primary)
    auxiliary = tuple(getattr(item.field, "value", item.field) for item in other_fields)
    domain = solution.function_space.mesh
    physical_shape = tuple(getattr(solution, "ufl_shape", ()))
    vector_solution = len(physical_shape) == 1
    from ..fields import _warp_vector
    can_warp = _warp_vector(solution)
    if vector_solution and not can_warp and deformation_scale:
        raise ValueError("Cannot deform geometry with a non-displacement vector field.")
    physical_components = int(physical_shape[0]) if vector_solution else None
    geometry_dimension = int(domain.geometry.x.shape[1])
    stored_components = geometry_dimension if vector_solution else None
    primary_method = str(primary.processing.get("method", ""))
    modal_shape = (
        vector_solution and primary_method in {"generalized_hermitian_eigenproblem", "buckling_eigenproblem"}
    )
    if modal_shape:
        storage_name = str(getattr(solution, "name", "") or primary.name)
        warp_semantic = "Buckling mode" if primary_method == "buckling_eigenproblem" else "Mode shape"
    elif can_warp:
        storage_name = "U"
        warp_semantic = "Displacement"
    else:
        storage_name = str(getattr(solution, "name", "") or primary.name)
        warp_semantic = None
    selected_path = Path(path)
    from ..elements._composite_tet_dolfinx import is_composite_space
    composite = is_composite_space(solution.function_space)
    auxiliary_names = tuple(str(getattr(f, "name", "Field")) for f in auxiliary)
    if composite:
        from ._composite_tet import CompositeTetTimeSeries, _composite_storage_name

        storage_name = _composite_storage_name(storage_name, primary=True)
        auxiliary_names = tuple(_composite_storage_name(n, primary=False) for n in auxiliary_names)
    pairs = ((primary.name, storage_name),) + tuple(
        (item.name, name) for item, name in zip(other_fields, auxiliary_names, strict=True)
    )
    aliases = _result_field_aliases(
        result, pairs, warp_semantic=warp_semantic if can_warp else None,
        magnitude=can_warp and not composite and domain.comm.size == 1, comm=domain.comm,
    )
    if composite:
        if deformation_scale != 0:
            raise NotImplementedError("Composite fields use reference geometry; apply Warp By Vector in ParaView.")
        if selected_path.suffix.lower() != ".xdmf":
            raise ValueError("Composite result output requires an .xdmf path.")
        with CompositeTetTimeSeries(selected_path, solution) as writer:
            writer.write_fields(float(time), solution, *auxiliary)
        layout, backend, paraview = "exact_piecewise_linear_subtets", "agentfem_composite_xdmf", None
    elif domain.comm.size == 1:
        from ._components import result_component_declarations
        write_unified_xdmf_series(
            selected_path,
            (SimpleNamespace(solution=solution, load_factor=float(time)),),
            (auxiliary,),
            deformation_scale=float(deformation_scale),
            primary_name=storage_name,
            primary_semantic_name=warp_semantic,
            component_names=result_component_declarations(
                result, writable, primary, storage_name, geometry_dimension),
        )
        layout = "single_uniform_grid"
        backend = "agentfem_unified_xdmf"
        paraview = None
    else:
        from .. import io

        coordinate_maps = getattr(domain.geometry, "cmaps", ())
        degree = int(getattr(coordinate_maps[0], "degree", 1) if coordinate_maps else 1)
        output_fields = (
            io.interpolate_for_xdmf(solution, degree=degree, name=storage_name),
            *auxiliary,
        )
        with io.XDMFTimeSeries(selected_path, domain) as writer:
            writer.write_fields(float(time), *output_fields)
        paraview = selected_path.with_suffix(".pvd")
        with io.ParaViewTimeSeries(paraview, domain) as writer:
            writer.write_fields(float(time), *output_fields)
        layout = "scientific_xdmf_plus_single_paraview_dataset"
        backend = "dolfinx_collective_xdmf_and_vtk"
    hdf5 = selected_path.with_suffix(".h5")
    artifacts = ResultFieldArtifacts(
        xdmf=selected_path,
        hdf5=hdf5 if hdf5.exists() else None,
        paraview=paraview,
        backend=backend,
        layout=layout,
        geometry=("deformed" if float(deformation_scale) != 0.0 else "reference"),
        warp_field=(storage_name if can_warp else None),
        warp_field_semantic=warp_semantic,
        physical_components=physical_components,
        stored_components=stored_components,
        geometry_dimension=geometry_dimension,
        physical_model_dimension=int(domain.geometry.dim),
        warp_compatible=bool(
            can_warp and stored_components == geometry_dimension
        ),
        field_names=tuple(item.name for item in writable),
        omitted_fields=tuple(
            item.name
            for item in live
            if item.location == "quadrature_points"
            or item.name in recovered_discontinuous
        ),
    )
    artifacts._field_aliases.update(aliases)
    return artifacts


def attach_result_field_output(
    result,
    path,
    *,
    time: float = 0.0,
    names=(),
    deformation_scale: float = 0.0,
    strict: bool = False,
):
    """Write and register one result dataset without hiding solve success."""

    selected_path = Path(path)
    try:
        artifacts = write_result_fields(
            result,
            selected_path,
            time=time,
            names=names,
            deformation_scale=deformation_scale,
        )
        result.metadata["field_output"] = artifacts.summary()
        result.metadata["field_output"].update(frame_count=1, frame_times=[float(time)])
        result.metadata["field_output_fields"] = {
            "included": artifacts.field_names,
            "omitted": artifacts.omitted_fields,
            "recoveries": {
                name: result.fields[name].processing["source_field"]
                for name in artifacts.field_names
                if name in result.fields
                and "source_field" in result.fields[name].processing
            },
        }
        result.add_artifact("fields_xdmf", artifacts.xdmf)
        if artifacts.hdf5 is not None:
            result.add_artifact("fields_hdf5", artifacts.hdf5)
        if artifacts.paraview is not None:
            result.add_artifact("fields_paraview", artifacts.paraview)
        raw_records = tuple(
            item
            for item in result.fields.values()
            if item.location == "quadrature_points"
            and item.field is not None
        )
        if raw_records:
            from .integration_points import write_integration_point_fields

            raw_path = selected_path.with_name(
                f"{selected_path.stem}.integration-points.h5"
            )
            raw = write_integration_point_fields(result, raw_path)
            result.metadata["integration_point_output"] = raw.summary()
            result.add_artifact("integration_points_hdf5", raw.hdf5)
    except Exception as exc:
        result.status = "completed_with_output_errors"
        result.metadata["field_output"] = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "requested_path": str(selected_path),
        }
        if strict:
            raise
        warnings.warn(
            f"Simulation completed, but field output failed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


def _discontinuous_visualization_recoveries(result) -> dict[str, str]:
    """Plan source-to-cell-average names without mutating a result."""

    recovered: dict[str, str] = {}
    for item in tuple(result.fields.values()):
        if item.field is None or item.location == "quadrature_points":
            continue
        function = getattr(item.field, "value", item.field)
        if not _is_discontinuous(function):
            continue
        if _element_degree(function.function_space) == 0:
            continue
        # A primary nodal DG1 field has its own cell-local point grid.
        # DOLFINx vtk_mesh(space) preserves both traces at a shared facet.
        space = function.function_space
        if (item.processing.get("method") == "primary_finite_element_solution"
                and space.mesh.comm.size == 1 and _element_degree(space) == 1
                and space.element.basix_element.family.name == "P"
                and space.element.basix_element.interpolation_is_identity):
            continue
        recovered[item.name] = f"{item.name}_CELL"
    return recovered


def _recover_discontinuous_visualization_fields(
    result,
    *,
    sources: set[str] | None = None,
) -> dict[str, str]:
    """Add explicit DG0 cell averages for non-DG0 discontinuous fields.

    XDMF ``Center=\"Cell\"`` stores one scalar/vector/tensor value per cell and
    therefore cannot represent the multiple local moments of DPC1 or DGk,
    ``k > 0``.  The exact finite-element field remains live in
    :class:`SimulationResult`; this output boundary adds a separately named
    ``*_CELL`` global-L2 projection, which is the physical cell average, and
    returns the source-to-recovery mapping used to omit only the incompatible
    representation from the visualization dataset.
    """

    planned = _discontinuous_visualization_recoveries(result)
    recovered: dict[str, str] = {}
    for item in tuple(result.fields.values()):
        recovered_name = planned.get(item.name)
        if recovered_name is None:
            continue
        if sources is not None and item.name not in sources:
            continue
        recovered[item.name] = recovered_name
        if recovered_name in result.fields:
            existing = result.fields[recovered_name]
            required_processing = {
                "source_position": "discontinuous_finite_element_dofs",
                "source_field": item.name,
                "method": "global_l2_projection",
                "representation": "cell_average",
                "target_space": "DG0",
            }
            if (
                existing.field is None
                or existing.location != "cells"
                or any(
                    existing.processing.get(key) != value
                    for key, value in required_processing.items()
                )
            ):
                raise ValueError(
                    f"Visualization recovery name {recovered_name!r} already "
                    f"exists but is not the DG0 cell average of {item.name!r}. "
                    "Choose a non-conflicting scientific field name."
                )
            continue
        function = getattr(item.field, "value", item.field)
        from .projection import project

        field = project(
            function,
            domain=function.function_space.mesh,
            family="DG",
            degree=0,
            name=recovered_name,
        )
        result.add_field(
            recovered_name,
            field,
            unit=item.unit,
            location="cells",
            description=(
                f"Physical cell average recovered from the higher-order "
                f"discontinuous field {item.name}."
            ),
            processing={
                "source_position": "discontinuous_finite_element_dofs",
                "source_field": item.name,
                "source_space_degree": _element_degree(function.function_space),
                "method": "global_l2_projection",
                "representation": "cell_average",
                "target_space": "DG0",
                "postprocessed": True,
                "nodal_extrapolation": False,
                "interelement_smoothing": False,
                "material_boundary_averaging": False,
            },
        )
    return recovered


def _is_discontinuous(function) -> bool:
    """Return the element discontinuity flag without relying on family text."""

    element = function.function_space.element
    basix_element = getattr(element, "basix_element", None)
    # CR traces agree only in facet moments, not at shared vertices. Treat
    # them as broken fields for visualization rather than inventing nodal data.
    if str(getattr(getattr(basix_element, "family", None), "name", "")) == "CR":
        return True
    discontinuous = getattr(basix_element, "discontinuous", None)
    if discontinuous is not None:
        return bool(discontinuous)
    family = str(function.function_space.ufl_element().family()).lower()
    return "discontinuous" in family or family in {"dg", "dp", "dpc"}


def _unified_field_values(
    field,
    *,
    solution_space,
    point_count: int,
    cell_count: int,
) -> tuple[str, np.ndarray]:
    """Return XDMF center and values for one supported finite-element field."""

    function = field.field if hasattr(field, "field") else field
    discontinuous = _is_discontinuous(function)
    values = np.asarray(function.x.array)
    value_shape = tuple(getattr(function, "ufl_shape", ()))
    value_size = int(np.prod(value_shape)) if value_shape else 1

    if discontinuous:
        degree = _element_degree(function.function_space)
        # A DG displacement and its rate can share the very same nodal
        # space. Preserve both traces, including coincident interface dofs.
        if degree > 0 and function.function_space == solution_space:
            shaped = values.reshape(point_count, value_size)
            return "Node", shaped[:, 0] if value_size == 1 else shaped
        if degree != 0 or values.size != cell_count * value_size:
            raise ValueError(
                f"Discontinuous field {function.name!r} is degree {degree}; "
                "single-grid XDMF currently accepts cellwise DG0 fields. "
                "Project to DG0 for cell output or use a dedicated high-order "
                "visualization backend."
            )
        cell_dofs = np.asarray(function.function_space.dofmap.list)
        if cell_dofs.shape != (cell_count, 1):
            raise ValueError("DG0 result output requires one block dof per cell.")
        shaped = values.reshape(cell_count, value_size)[cell_dofs[:, 0]]
        return "Cell", shaped[:, 0] if value_size == 1 else shaped

    # Equal coefficient counts do not establish equal nodal numbering/basis.
    # Always transfer a continuous auxiliary field through the primary's nodal
    # output element. This is a presentation interpolation, never state copying.
    import basix.ufl
    target_element = basix.ufl.wrap_element(solution_space.ufl_element().basix_element)
    if value_shape:
        target_element = basix.ufl.blocked_element(target_element, shape=value_shape)
    target_space = fem.functionspace(solution_space.mesh, target_element)
    interpolated = fem.Function(target_space, name=function.name)
    interpolated.interpolate(function)
    values = np.asarray(interpolated.x.array)
    if values.size != point_count * value_size:
        raise ValueError(
            f"Point field {function.name!r} does not align with the output mesh "
            f"({values.size} values for {point_count} points)."
        )
    shaped = values.reshape(point_count, value_size)
    # Collapsing a mixed field may renumber its nodes. Interpolation fixes
    # the basis, not the ordering: pair the same local node on each cell.
    # Coordinate matching would merge distinct nodes at a shared interface.
    primary = np.asarray(solution_space.dofmap.list)
    auxiliary = np.asarray(target_space.dofmap.list)
    if not np.array_equal(primary, auxiliary):
        if primary.shape != auxiliary.shape:
            raise ValueError("Point fields must share the output element's local nodes.")
        order = np.full(point_count, -1, dtype=auxiliary.dtype)
        order[primary] = auxiliary
        if np.any(order < 0) or not np.array_equal(order[primary], auxiliary):
            raise ValueError("Inconsistent point numbering in the output mesh.")
        shaped = shaped[order]
    return "Node", shaped[:, 0] if value_size == 1 else shaped


def _visualization_vector_values(values, field, *, components: int = 3) -> np.ndarray:
    """Pad physical vectors to the coordinate dimension for VTK/ParaView.

    A two-dimensional finite-element field remains a two-component unknown in
    memory.  XDMF/VTK presentation geometry is nevertheless stored as XYZ, so
    a zero out-of-plane component is added only to the visualization array.
    Scalars and tensors are returned unchanged.
    """

    array = np.asarray(values)
    shape = tuple(getattr(field, "ufl_shape", ()))
    if len(shape) != 1 or array.ndim != 2:
        return array
    physical_components = int(shape[0])
    selected_components = int(components)
    if physical_components != 2 or physical_components >= selected_components:
        return array
    padded = np.zeros((array.shape[0], selected_components), dtype=array.dtype)
    padded[:, :physical_components] = array
    return padded


def read_unified_xdmf_series(xdmf_path) -> tuple[object, ...]:
    """Read AgentFEM's compact XDMF/HDF5 frames as PyVista grids.

    This reader is intentionally small and schema-specific. General XDMF
    readers such as ParaView remain the primary interoperability path.
    """

    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "Reading unified XDMF frames requires optional `pyvista`."
        ) from exc

    xdmf = Path(xdmf_path)
    h5_path = xdmf.with_suffix(".h5")
    grids = []
    with h5py.File(h5_path, "r") as h5:
        if h5.attrs.get("agentfem_schema") != "agentfem.unified-xdmf":
            raise ValueError(f"{h5_path} is not an AgentFEM unified XDMF store.")
        connectivity = np.asarray(h5["Mesh/Topology"])
        nodes_per_cell = int(h5.attrs["nodes_per_cell"])
        vtk_cell_type = int(h5.attrs["vtk_cell_type"])
        vtk_topology = np.column_stack(
            (
                np.full(connectivity.shape[0], nodes_per_cell, dtype=np.int64),
                connectivity,
            )
        ).reshape(-1)
        cell_types = np.full(
            connectivity.shape[0],
            vtk_cell_type,
            dtype=np.uint8,
        )
        for frame_name in sorted(h5["Frames"]):
            frame = h5[f"Frames/{frame_name}"]
            grid = pv.UnstructuredGrid(
                vtk_topology,
                cell_types,
                np.asarray(frame["Geometry"]),
            )
            for name, dataset in frame["Point"].items():
                grid.point_data[name] = np.asarray(dataset)
            for name, dataset in frame["Cell"].items():
                grid.cell_data[name] = np.asarray(dataset)
            grid.field_data["load_factor"] = np.asarray(
                [float(frame.attrs["load_factor"])]
            )
            grids.append(grid)
    return tuple(grids)


def write_deformed_vtk_series(
    pvd_path,
    snapshots,
    cell_fields,
    *,
    deformation_scale: float = 1.0,
) -> tuple[Path, tuple[Path, ...]]:
    """Write one deformed VTU grid per frame and a ParaView PVD collection.

    Every VTU contains the deformed coordinates, nodal displacement, and all
    requested cell fields on the same grid. This is a presentation product;
    the reference-configuration XDMF remains the scientific FE record.
    """

    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "Deformed PVD/VTU output requires the optional dependency `pyvista`."
        ) from exc

    selected = tuple(snapshots)
    fields_by_frame = tuple(cell_fields)
    if len(selected) != len(fields_by_frame):
        raise ValueError("Snapshots and cell-field frames must have equal length.")
    pvd = Path(pvd_path)
    pvd.parent.mkdir(parents=True, exist_ok=True)
    frame_directory = pvd.parent / f"{pvd.stem}_frames"
    frame_directory.mkdir(parents=True, exist_ok=True)
    frame_paths = []
    for frame_index, (snapshot, fields) in enumerate(zip(selected, fields_by_frame)):
        solution = snapshot.solution
        topology, cell_types, coordinates = plot.vtk_mesh(solution.function_space)
        grid = pv.UnstructuredGrid(topology, cell_types, coordinates)
        value_dimension = solution.ufl_shape[0]
        displacement_values = np.asarray(solution.x.array).reshape(
            -1,
            value_dimension,
        )
        if displacement_values.shape[0] != coordinates.shape[0]:
            raise ValueError(
                "Deformed output requires displacement dofs to match VTK points."
            )
        displacement = np.zeros_like(coordinates)
        displacement[:, :value_dimension] = displacement_values
        grid.points = coordinates + float(deformation_scale) * displacement
        grid.point_data["U"] = _visualization_vector_values(
            displacement_values,
            solution,
            components=coordinates.shape[1],
        )
        grid.point_data["UMAG"] = np.linalg.norm(displacement_values, axis=1)
        cell_count = len(cell_types)
        for field in fields:
            values = np.asarray(field.x.array)
            if values.size % cell_count:
                raise ValueError(
                    f"Cell field {field.name!r} does not align with VTK cells."
                )
            shaped = values.reshape(cell_count, -1)
            grid.cell_data[field.name] = (
                shaped[:, 0] if shaped.shape[1] == 1 else shaped
            )
        frame_path = frame_directory / f"{pvd.stem}_{frame_index:04d}.vtu"
        grid.save(frame_path, binary=True)
        frame_paths.append(frame_path)

    vtk_file = ET.Element("VTKFile", type="Collection", version="0.1")
    collection = ET.SubElement(vtk_file, "Collection")
    for snapshot, frame_path in zip(selected, frame_paths):
        ET.SubElement(
            collection,
            "DataSet",
            timestep=f"{float(snapshot.load_factor):.17g}",
            group="",
            part="0",
            file=frame_path.relative_to(pvd.parent).as_posix(),
        )
    tree = ET.ElementTree(vtk_file)
    ET.indent(tree, space="  ")
    tree.write(pvd, encoding="utf-8", xml_declaration=True)
    return pvd, tuple(frame_paths)


def _copy_named(function, name: str):
    output = fem.Function(function.function_space, name=name)
    output.x.array[:] = function.x.array
    output.x.scatter_forward()
    return output


def _xdmf_topology_type(cell_name: str, nodes_per_cell: int) -> str:
    normalized = str(cell_name).lower()
    topology_types = {
        ("interval", 2): "Polyline",
        ("interval", 3): "Edge_3",
        ("triangle", 3): "Triangle",
        ("triangle", 6): "Triangle_6",
        ("quadrilateral", 4): "Quadrilateral",
        ("quadrilateral", 8): "Quadrilateral_8",
        ("quadrilateral", 9): "Quadrilateral_9",
        ("tetrahedron", 4): "Tetrahedron",
        ("tetrahedron", 10): "Tetrahedron_10",
        ("hexahedron", 8): "Hexahedron",
        ("hexahedron", 20): "Hexahedron_20",
        ("hexahedron", 27): "Hexahedron_27",
        ("prism", 6): "Wedge",
        ("pyramid", 5): "Pyramid",
    }
    try:
        return topology_types[(normalized, int(nodes_per_cell))]
    except KeyError as exc:
        raise NotImplementedError(
            "No XDMF topology mapping for "
            f"{cell_name!r} with {nodes_per_cell} nodes per cell."
        ) from exc


def _data_item(
    parent,
    *,
    dimensions,
    value: str,
    number_type: str = "Float",
    precision: int = 8,
):
    attributes = {
        "Dimensions": " ".join(str(int(item)) for item in dimensions),
        "NumberType": number_type,
        "Format": "HDF",
    }
    if number_type != "Int":
        attributes["Precision"] = str(int(precision))
    item = ET.SubElement(parent, "DataItem", **attributes)
    item.text = value
    return item


def _attribute(grid, name: str, center: str, values, hdf_reference: str):
    array = np.asarray(values)
    component_count = 1 if array.ndim == 1 else int(array.shape[-1])
    if array.ndim >= 3:
        attribute_type = "Matrix"
    elif component_count == 1:
        attribute_type = "Scalar"
    elif component_count in {2, 3}:
        attribute_type = "Vector"
    elif component_count == 6:
        attribute_type = "Tensor6"
    elif component_count in {4, 9}:
        attribute_type = "Tensor"
    else:
        attribute_type = "Matrix"
    attribute = ET.SubElement(
        grid,
        "Attribute",
        Name=name,
        AttributeType=attribute_type,
        Center=center,
    )
    # Standard Vector/Tensor already declare their layout. Keep one DataItem
    # child: independent readers such as meshio reject extra Attribute children.
    # Viewer labels derive from AttributeType rather than redundant metadata.
    _data_item(
        attribute,
        dimensions=array.shape,
        value=hdf_reference,
    )
    return attribute
