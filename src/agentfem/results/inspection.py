# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only, optional VTK inspection of saved visualization frames."""

from numbers import Integral, Real
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _reader(path):
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError("Result viewing requires optional pyvista: install agentfem[visualization].") from exc
    source = Path(path)
    if source.suffix.lower() not in {".xdmf", ".xmf", ".vtu", ".vtk", ".pvd"}:
        raise ValueError("Select a local XDMF, VTU, VTK or PVD visualization artifact.")
    if not source.is_file():
        raise FileNotFoundError(source)
    reader = pv.get_reader(source, force_ext=".xdmf" if source.suffix.lower() == ".xmf" else None)
    times = tuple(float(value) for value in getattr(reader, "time_values", ()))
    if times and (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Saved frame times must be finite and strictly increasing.")
    return pv, reader, times


def _read(path, frame):
    # DOLFINx's standard per-field layout shares one reference mesh through
    # local XInclude pointers. Normalize only that proven layout, without
    # changing/copying numerical arrays or modifying the user's descriptor.
    if Path(path).suffix.lower() in {".xdmf", ".xmf"}:
        root = ET.parse(path).getroot()
        if any(item.tag.endswith("}include") for item in root.iter()):
            import tempfile
            from .xdmf_layout import consolidate_xdmf_fields
            with tempfile.TemporaryDirectory(prefix="agentfem-view-index-") as folder:
                normalized = consolidate_xdmf_fields(path, Path(folder) / "fields.xdmf")
                return _read(normalized, frame)
        if any(a.get('AttributeType', '').lower() == 'matrix'
               and len(a.find('DataItem').get('Dimensions', '').split()) == 2
               for a in root.iter('Attribute') if a.find('DataItem') is not None):
            import tempfile
            from ._xdmf_arrays import normalize_legacy_matrices
            with tempfile.TemporaryDirectory(prefix='agentfem-view-matrix-') as folder:
                normalized = normalize_legacy_matrices(path, Path(folder) / 'fields.xdmf')
                return _read_dataset(normalized, frame)
    return _read_dataset(path, frame)


def _read_dataset(path, frame):
    if isinstance(frame, (bool, np.bool_)) or not isinstance(frame, Integral):
        raise ValueError("frame must be an integer saved-frame index.")
    pv, reader, times = _reader(path)
    count = len(times) or 1
    index = int(frame) if frame >= 0 else count+int(frame)
    if not 0 <= index < count:
        raise IndexError(f"Saved-frame index {frame} is outside {count} available frames.")
    if times:
        reader.set_active_time_point(index)
    try:
        grid = reader.read()
    except RuntimeError as exc:
        raise ValueError(f"VTK could not read the selected result frame: {exc}") from exc
    while isinstance(grid, pv.MultiBlock):
        if len(grid) != 1 or grid[0] is None:
            raise ValueError("Expected one dataset per time; select the recommended combined-field artifact. Blocks are not merged automatically.")
        grid = grid[0]
    if not isinstance(grid, pv.DataSet) or grid.n_cells == 0 or grid.n_points == 0:
        raise ValueError("The selected frame contains no usable mesh.")
    if not np.isfinite(grid.points).all():
        raise ValueError("The selected frame contains nonfinite coordinates.")
    for association, data, expected in (("Cell", grid.cell_data, grid.n_cells),
                                        ("Node", grid.point_data, grid.n_points)):
        for name in data:
            if len(data[name]) != expected:
                raise ValueError(f"{association} field {name!r} has {len(data[name])} tuples; expected {expected}.")
    if Path(path).suffix.lower() in {'.xdmf', '.xmf'}:
        from ._components import attach_xdmf_components
        attach_xdmf_components(grid, ET.parse(path).getroot(), source=path)
    return grid.copy(deep=True), times, index


def read_visualization_frame(path, *, frame=-1):
    """Read one saved frame as a detached PyVista dataset, without solving.

    Negative indices follow Python convention. No interpolation, node merging,
    field recovery or geometry deformation is performed. Use the result's
    recommended visualization artifact, not an arbitrary per-field XDMF file.
    VTK owns format-specific connectivity and high-order cell interpretation.
    """
    return _read(path, frame)[0]


def inspect_visualization(path, *, frame=-1):
    """Describe saved times and selected-frame arrays without loading all frames.

    VTK cell identities describe display topology, not solver formulation or
    numerical qualification. A time coordinate has no inferred physical unit.
    """
    grid, times, index = _read(path, frame)
    def arrays(data):
        return [{"name": name, "shape": list(data[name].shape),
                 "dtype": str(data[name].dtype),
                 "components": [data.GetAbstractArray(name).GetComponentName(i)
                                for i in range(data.GetAbstractArray(name).GetNumberOfComponents())]}
                for name in data.keys()]
    # VTK, not a second connectivity table, owns display cell identities.
    unstructured = grid.cast_to_unstructured_grid()
    cell_types, counts = np.unique(unstructured.celltypes, return_counts=True)
    information = []
    if Path(path).suffix.lower() in {".xdmf", ".xmf"}:
        information = [{"name": item.get("Name"), "value": item.get("Value")}
                       for item in ET.parse(path).findall("Domain/Information")]
    return {"schema": "agentfem.visualization-inspection.v1", "source": str(Path(path)),
            "frame_count": len(times) or 1, "frame": index,
            "saved_times": list(times), "time": times[index] if times else None,
            "points": grid.n_points, "cells": grid.n_cells,
            "dataset_type": grid.GetClassName(),
            "information": information,
            "cell_types": [{"vtk_id": int(kind), "count": int(count)}
                           for kind, count in zip(cell_types, counts)],
            "point_fields": arrays(grid.point_data), "cell_fields": arrays(grid.cell_data),
            "scope": "Saved visualization data only; no solver support or scientific validation inferred"}


def deform_visualization_frame(grid, displacement, *, scale=1., reference_geometry=False):
    """Explicit display-only warp from a declared reference-geometry frame.

    Returns a deep copy with unchanged topology and point/cell arrays. The
    caller must establish reference geometry from its output contract: names
    such as U do not prove that displacement has not already been applied.
    """
    if reference_geometry is not True:
        raise ValueError("Warp requires an explicit reference-geometry declaration.")
    if (isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real)
            or not np.isfinite(scale)):
        raise ValueError("Deformation scale must be finite and real.")
    if displacement not in grid.point_data:
        raise ValueError("Displacement must be a node-associated field on this frame.")
    values = np.asarray(grid.point_data[displacement])
    if values.shape != (grid.n_points, 3) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError("Displacement must contain three finite components per node.")
    with np.errstate(over="raise", invalid="raise"):
        try:
            points = np.asarray(grid.points, dtype=float)+float(scale)*values
        except FloatingPointError as exc:
            raise ValueError("Deformed coordinates are not representable.") from exc
    if not np.isfinite(points).all():
        raise ValueError("Deformed coordinates are not finite.")
    result = grid.copy(deep=True)
    result.points = points
    return result


def _saved_field(path, field):
    """Resolve only an explicitly recorded alias, never guess by spelling."""
    if path.name != "result.json" or not field:
        return field, ()
    from .._project_records import load_record
    record, _ = load_record(path, require_result=True)
    output = (record.get("metadata") or {}).get("field_output") or {}
    aliases = output.get("field_aliases") or {}
    if not isinstance(aliases, dict) or any(not isinstance(v, str) or not v for v in aliases.values()):
        raise ValueError("Invalid recorded field aliases.")
    saved = aliases.get(field, field)
    records = [entry for entry in record.get("field_records", ())
               if aliases.get(entry["name"], entry["name"]) == saved]
    if len({entry["name"] for entry in records}) > 1:
        raise ValueError(f"Ambiguous recorded field alias {saved!r}. Select a field file.")
    return saved, records


def probe_visualization(path, *, field, node=None, cell=None, frame=-1):
    """Read one saved array tuple. Indices belong to the display mesh of this frame."""
    from .._viewer_files import ResultDirectory

    if (node is None) == (cell is None):
        raise ValueError("Choose exactly one node or cell index.")
    index = node if node is not None else cell
    if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
        raise ValueError("Display index must be a nonnegative integer.")
    selected = Path(path).expanduser().resolve(strict=True)
    source = ResultDirectory(selected.parent).result(selected)
    field, records = _saved_field(selected, field)
    association = "point" if node is not None else "cell"
    if isinstance(frame, (bool, np.bool_)) or not isinstance(frame, Integral):
        raise ValueError("frame must be an integer saved-frame index.")
    from ._xdmf_arrays import unified_tuple
    sample = unified_tuple(source, int(frame), "Node" if node is not None else "Cell", field, index)
    if sample is None:
        try:
            grid, times, saved = _read(source, frame)
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        data = grid.point_data if node is not None else grid.cell_data
        if field not in data or index >= len(data[field]):
            raise ValueError(f"No {association} field {field!r} at index {index} in frame {saved}.")
        raw = np.asarray(data[field][index])
        time = times[saved] if times else None
    else:
        saved, time, raw = sample
    if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Selected value must be numeric and finite.")
    location = "nodes" if node is not None else "cells"
    matches = [item for item in records if item.get("location") == location]
    unit = matches[0].get("unit") if len(matches) == 1 else None
    return {"schema": "agentfem.visualization-probe.v1", "source": str(source),
            "frame": saved, "time": time,
            "association": association, "index": int(index), "field": field,
            "value": raw.tolist(), "unit": unit, "scope": "saved_display_mesh_index"}
