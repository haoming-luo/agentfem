# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit tuple/matrix dimensions for portable XDMF field arrays."""
from contextlib import ExitStack
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def unified_tuple(source, frame, center, field, index):
    """Read one tuple from a unified AgentFEM store; leave other layouts to VTK."""
    import h5py
    from ._components import saved_components

    if source.suffix.lower() not in {".xdmf", ".xmf"}:
        return None
    root = ET.parse(source)
    collections = root.findall("./Domain/Grid")
    if (len(collections) != 1 or collections[0].get("CollectionType") != "Temporal"
            or collections[0].get("Name") != "Results"):
        return None
    grids = collections[0].findall("Grid")
    gathered = bool(grids) and grids[0].get("Name") == "Step0"
    pattern = "Step{}" if gathered else "Frame_{:04d}"
    if not grids or any(g.get("Name") != pattern.format(i) or g.get("GridType") != "Uniform"
                        or len(g.findall("Time")) != 1 for i, g in enumerate(grids)):
        return None
    times = [float(g.find("Time").get("Value", "nan")) for g in grids]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Saved frame times must be finite and strictly increasing.")
    saved = frame if frame >= 0 else len(grids) + frame
    if not 0 <= saved < len(grids):
        raise ValueError(f"Saved-frame index {frame} is outside {len(grids)} available frames.")
    grid = grids[saved]
    # Open only files referenced by this frame, using the two layouts
    # published by the serial writer. No general XDMF interpretation here.
    items = list(grid.iter("DataItem"))
    if not items or any(len(item) or item.get("Format") != "HDF" or not item.text for item in items):
        return None
    files = {item.text.strip().rsplit(":", 1)[0] for item in items}
    base = source.with_suffix(".h5").name
    mesh = f"{source.stem}-data/mesh.h5"
    data = f"{source.stem}-data/frame-{saved:04d}.h5"
    if files == {base}:
        mesh = data = base
    elif files != {mesh, data}:
        return None
    with ExitStack() as stack:
        stores = {name: stack.enter_context(h5py.File(source.parent / name, "r")) for name in files}
        for name, store in stores.items():
            schema = "agentfem.unified-xdmf" if name == mesh else "agentfem.immutable-xdmf-frame"
            if store.attrs.get("agentfem_schema") != schema or store.attrs.get("schema_version") != "0.1.0":
                return None
        if gathered != (stores[data].attrs.get("writer") == "collective_gather_to_root"):
            return None
        components = saved_components(stores[data])
        if root.findall(".//Attribute/Information"):
            return None  # retain VTK's explicit component declaration checks

        def array(element, filename, key):
            children = element.findall("DataItem") if element is not None else []
            if len(children) != 1 or children[0].text.strip() != f"{filename}:/{key}":
                raise ValueError("Inconsistent unified XDMF array reference.")
            dataset = stores[filename].get(key)
            shape = tuple(int(n) for n in children[0].get("Dimensions", "").split())
            if (not isinstance(dataset, h5py.Dataset) or dataset.dtype.kind not in "fiu"
                    or dataset.shape != shape or not shape or min(shape) <= 0):
                raise ValueError(f"Invalid unified XDMF dataset {key}.")
            return dataset

        prefix = f"Frames/{saved:04d}"
        cells = array(grid.find("Topology"), mesh, "Mesh/Topology")
        shared = grid.findtext("Geometry/DataItem", "").strip() == f"{mesh}:/Mesh/ReferenceGeometry"
        points = (array(grid.find("Geometry"), mesh, "Mesh/ReferenceGeometry") if shared else
                  array(grid.find("Geometry"), data, f"{prefix}/Geometry"))
        if points.shape != (len(points), 3) or len(cells.shape) != 2:
            raise ValueError("Invalid saved mesh.")
        if prefix not in stores[data] or stores[data][prefix].attrs.get("load_factor") != times[saved]:
            raise ValueError("Inconsistent saved time.")
        fields = {}
        for attr in grid.findall("Attribute"):
            at, name = attr.get("Center"), attr.get("Name")
            if at not in {"Node", "Cell"} or not name or "/" in name or (at, name) in fields:
                raise ValueError("Invalid or duplicate saved field.")
            group = "Point" if at == "Node" and not gathered else at
            values = array(attr, data, f"{prefix}/{group}/{name}")
            if len(values) != len(points if at == "Node" else cells):
                raise ValueError(f"Wrong tuple count for {name!r}.")
            if name in components and len(components[name]) != np.prod(values.shape[1:]):
                raise ValueError(f"Stored component names disagree with field {name!r}.")
            kind = attr.get("AttributeType")
            if not ((kind == "Scalar" and values.ndim == 1)
                    or (kind == "Vector" and values.shape[1:] == (3,))
                    # Older unified files store 2D tensors and arbitrary
                    # state matrices as flat tuples. Keep the on-disk order.
                    or (kind == "Tensor" and values.shape[1:] in {(4,), (9,)})
                    or (kind == "Matrix" and values.ndim in {2, 3})):
                return None
            fields[at, name] = values
        if (center, field) not in fields or index >= len(fields[center, field]):
            raise ValueError(f"No {center} field {field!r} at index {index} in frame {saved}.")
        for start in range(0, len(points), 65536):
            if not np.isfinite(points[start:start+65536]).all():
                raise ValueError("The selected frame contains nonfinite coordinates.")
        value = np.asarray(fields[center, field][index])
        return saved, times[saved], value.ravel() if value.ndim else value


def visualization_values(values, value_shape):
    """Separate mesh tuples from arbitrary state components; no numerical change."""
    array = np.asarray(values)
    shape = tuple(value_shape)
    if not shape or int(np.prod(shape)) == 1:
        return array.reshape(-1)
    if shape == (2,) and array.shape[1] == 2:
        return np.pad(array, ((0, 0), (0, 1)))
    if shape in {(2,), (3,), (3, 3)}:
        return array
    matrix_shape = shape if len(shape) == 2 else (1, int(np.prod(shape)))
    return array.reshape((array.shape[0], *matrix_shape))


def legacy_matrix(attribute):
    """VTK expects nine Tensor components, even when the problem is planar."""
    item = attribute.find('DataItem')
    if item is None:
        return False
    dims = item.get('Dimensions', '').split()
    kind = attribute.get('AttributeType', '').lower()
    return len(dims) == 2 and (kind == 'matrix' or (kind == 'tensor' and dims[1] == '4'))


def normalize_legacy_matrices(source, destination):
    """Return a read-only temporary index for legacy (tuple, component) matrices."""
    import h5py

    source = Path(source).resolve()
    tree = ET.parse(source)
    changed = False
    for attribute in tree.findall('.//Attribute'):
        if not legacy_matrix(attribute):
            continue
        item = attribute.find('DataItem')
        dimensions = tuple(int(x) for x in item.get('Dimensions', '').split())
        if min(dimensions) <= 0 or item.get('Format', '').upper() != 'HDF' or len(item):
            raise ValueError('Legacy Matrix fields require a direct HDF array with positive dimensions.')
        filename, key = (item.text or '').strip().rsplit(':', 1)
        with h5py.File(source.parent / filename, 'r') as handle:
            if handle[key].shape != dimensions:
                raise ValueError('Legacy Matrix dimensions disagree with the saved HDF array.')
        if attribute.get('AttributeType', '').lower() == 'tensor':
            attribute.set('AttributeType', 'Matrix')
            item.set('Dimensions', f'{dimensions[0]} 2 2')
        else:
            item.set('Dimensions', f'{dimensions[0]} 1 {dimensions[1]}')
        changed = True
    if not changed:
        return source
    # The temporary index is elsewhere; heavy arrays stay in their original files.
    for item in tree.iter('DataItem'):
        if item.get('Format', '').upper() == 'HDF':
            filename, key = (item.text or '').strip().rsplit(':', 1)
            item.text = f'{(source.parent / filename).resolve()}:{key}'
    tree.write(destination, encoding='utf-8', xml_declaration=True)
    return Path(destination)
