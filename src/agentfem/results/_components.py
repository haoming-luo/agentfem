# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Component labels from declared field layout, never from field names."""
import json
from collections.abc import Mapping
from pathlib import Path


def component_declarations(mapping):
    """Validate explicit labels without interpreting their physical meaning."""
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError("component_names must map field names to component names.")
    result = {}
    for field, names in mapping.items():
        if not isinstance(field, str) or not field.strip() or isinstance(names, str):
            raise ValueError("Component declarations require a field name and a sequence of labels.")
        names = tuple(names)
        if (not names or any(not isinstance(s, str) or not s.strip() or len(s) > 80 for s in names)
                or len(set(names)) != len(names)):
            raise ValueError("Component names must be nonempty, distinct strings of at most 80 characters.")
        result[field] = names
    return result


def _component_labels(shape, study):
    assumption = (study.get("assumption") if isinstance(study, Mapping)
                  else getattr(study, "assumption", None))
    if assumption == "axisymmetric":
        if shape == (2,):
            return ("R", "Z")
        if shape == (3, 3):
            return tuple(a + b for a in ("R", "θ", "Z") for b in ("R", "θ", "Z"))
    return ()


def attach_component_metadata(result, items, *, study=None):
    """Keep physical axes on live fields, including integration points without XDMF."""
    step = result.metadata.get("step") or {}
    step = step if isinstance(step, Mapping) else {}
    study = study or step.get("study") or result.metadata.get("study")
    for item in items:
        if "component_names" not in item.processing:
            function = getattr(item.field, "value", item.field)
            names = _component_labels(tuple(getattr(function, "ufl_shape", ())), study)
            if names:
                item.processing["component_names"] = list(names)


def component_index(field, selector, *, study=None):
    """Resolve an explicit field label or a shape-checked numerical index."""
    from numbers import Integral
    from math import prod

    raw = getattr(field, "field", field)
    raw = getattr(raw, "value", raw)
    shape = tuple(getattr(raw, "ufl_shape", getattr(raw, "value_shape", ())))
    if not shape:
        raise ValueError("Component selection requires a live vector or tensor field.")
    if isinstance(selector, tuple):
        if len(selector) != len(shape) or not all(
                isinstance(i, Integral) and not isinstance(i, bool) and 0 <= i < n
                for i, n in zip(selector, shape)):
            raise ValueError(f"Invalid component {selector!r} for shape {shape}.")
        return tuple(map(int, selector))
    if isinstance(selector, str):
        names = getattr(field, "processing", {}).get("component_names")
        if names is None:
            names = _component_labels(shape, study)
        if len(names) != prod(shape):
            raise ValueError("Named component requires matching component_names or an axisymmetric study.")
        if selector in names:
            selector = names.index(selector)
        else:
            def key(s):
                return s.casefold().replace("theta", "θ")
            matches = [i for i, name in enumerate(names) if key(selector) == key(name)]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous component {selector!r}; available: {tuple(names)}.")
            selector = matches[0]
    if not isinstance(selector, Integral) or isinstance(selector, bool) or not 0 <= selector < prod(shape):
        raise ValueError(f"Invalid component {selector!r} for shape {shape}.")
    index = []
    for n in reversed(shape):
        selector, j = divmod(int(selector), n)
        index.append(j)
    return tuple(reversed(index))


def component(field, selector, *, study=None):
    """Take a named component of a live field, UFL expression or quadrature state.

    With an axisymmetric Study, displacements are (R, Z) and material tensors
    (R, θ, Z). For example, component(result.fields["S"], "ZZ") returns
    rank-owned stress samples. Regular fields and UFL expressions return a
    scalar expression for integration or evaluation. Raw expressions require
    study=... for physical labels; explicit field labels always take priority.
    """
    index = component_index(field, selector, study=study)
    source = getattr(field, "sampling", None)
    if source is None and hasattr(field, "value_shape") and hasattr(field, "function"):
        source = field
    if source is not None:
        return source.owned_values[(slice(None), *index)]
    raw = getattr(field, "field", field)
    return getattr(raw, "value", raw)[index]


def result_component_declarations(result, writable, primary, primary_name, storage_components):
    """Use explicit field labels or the declared axisymmetric Study basis."""
    writable = tuple(writable)
    attach_component_metadata(result, writable)
    declarations = {}
    for item in writable:
        function = getattr(item.field, "value", item.field)
        shape = tuple(getattr(function, "ufl_shape", ()))
        names = item.processing.get("component_names")
        if names is None:
            continue
        name = primary_name if item is primary else str(getattr(function, "name", item.name))
        names = component_declarations({name: names})[name]
        count = 1
        for size in shape:
            count *= int(size)
        if len(names) != count:
            raise ValueError(f"Component-name count does not match field {item.name!r}.")
        if shape == (2,) and storage_components == 3:
            names = (*names, "Padding")
        declarations[name] = names
    return component_declarations(declarations)


def declared_components(kind, count):
    if kind.lower() == 'vector' and count in (2, 3):
        return tuple('XYZ'[:count])
    if kind.lower() == 'tensor' and count in (4, 9):
        axes = 'XY' if count == 4 else 'XYZ'
        return tuple(a+b for a in axes for b in axes)
    return ()  # Tensor6 / arbitrary state arrays require explicit ordering.


def stress_components(stress, *labels, study=None):
    """Extract ordered true tensor components from sampled symmetric stresses.

    Leading sample dimensions are preserved. Use e.g. "XX", "YY", "XY"
    for Cartesian samples, or "RR", "ZZ", "RZ" for (R, theta, Z).
    "Tresca" is the largest principal difference, not half that value.
    It requires all three normal stresses: never infer the missing stress.
    """
    import numpy as np
    from .._observations import _require_unmasked

    _require_unmasked(stress, label="Stress samples")
    s = np.asarray(stress)
    if (s.shape[-2:] not in ((2, 2), (3, 3)) or s.dtype.kind not in "fiu"
            or not np.isfinite(s).all()):
        raise ValueError("Supply finite real symmetric 2x2 or 3x3 stress samples.")
    s = s.astype(float, copy=False)
    scale = np.max(np.abs(s), axis=(-2, -1))
    if np.any(np.max(np.abs(s - s.swapaxes(-2, -1)), axis=(-2, -1)) > 1e-12 * scale):
        raise ValueError("Expected symmetric stress at every sample.")
    names = _component_labels(s.shape[-2:], study)
    if not names:
        assumption = study.get("assumption") if isinstance(study, Mapping) else getattr(study, "assumption", None)
        if assumption == "axisymmetric":
            raise ValueError("Axisymmetric stress requires a full (R, theta, Z) tensor.")
        names = declared_components("tensor", s.shape[-1]**2)
    if not labels:
        raise ValueError("Select at least one stress component.")
    components = []
    for label in labels:
        key = str(label).upper().replace("THETA", "θ").replace("Θ", "θ")
        if key == "TRESCA" and s.shape[-1] == 3:
            components.append(np.ptp(np.linalg.eigvalsh(s), axis=-1))
        elif key in names:
            i, k = divmod(names.index(key), s.shape[-1])
            components.append(s[..., i, k])
        else:
            raise ValueError(f"Unknown stress component {label!r} for {names}.")
    return np.stack(components, axis=-1)


def saved_components(handle):
    payload = handle.attrs.get("agentfem_component_names")
    return component_declarations(json.loads(payload)) if payload is not None else {}


def attach_xdmf_components(grid, root, *, source=None):
    declarations = {}
    file_declarations = {}
    for attr in root.findall('.//Attribute'):
        association = attr.get('Center', 'Node')
        name = attr.get('Name')
        data = grid.cell_data if association == 'Cell' else grid.point_data
        if association not in ('Cell', 'Node') or name not in data:
            continue
        array = data.GetArray(name)
        count = array.GetNumberOfComponents()
        names = declared_components(attr.get('AttributeType', ''), count)
        explicit = None
        item = attr.find('DataItem')
        if source is not None and item is not None and item.get('Format', '').upper() == 'HDF':
            import h5py
            filename, _ = (item.text or '').strip().rsplit(':', 1)
            path = (Path(source).parent / filename).resolve()
            if path not in file_declarations:
                with h5py.File(path, 'r') as handle:
                    file_declarations[path] = saved_components(handle)
            explicit = file_declarations[path].get(name)
            if explicit is not None:
                if len(explicit) != count:
                    raise ValueError(f"Stored component names disagree with field {name!r}.")
                names = explicit
        for info in attr.findall('Information'):
            if info.get('Name') == 'component_names':
                try:
                    parsed = json.loads(info.get('Value', ''))
                    if isinstance(parsed, list) and len(parsed) == count and all(isinstance(s, str) and 0 < len(s) <= 80 for s in parsed):
                        if explicit is not None and tuple(parsed) != explicit:
                            raise ValueError(f"Conflicting component names for field {name!r}.")
                        names = tuple(parsed)
                except json.JSONDecodeError:
                    pass
        key = (association, name)
        if key in declarations and declarations[key] != names:
            raise ValueError(f"Conflicting time-series component names for field {name!r}.")
        else:
            declarations[key] = names
    for (association, name), names in declarations.items():
        array = (grid.cell_data if association == 'Cell' else grid.point_data).GetArray(name)
        for i, label in enumerate(names):
            array.SetComponentName(i, label)
