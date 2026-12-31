# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Final accepted fields shared by shell formulations."""
from collections.abc import Mapping
from os import PathLike


def shell_output_path(output):
    if output is not None and not isinstance(output, (str, PathLike)):
        raise TypeError("Shell final-field output expects a file path, not an OutputPlan.")
    return output


def section_selection(selected, validate):
    """Resolve iterators and reject invalid section requests before advancing."""
    if selected is None:
        return {}
    if not isinstance(selected, Mapping):
        raise TypeError("Pass section_fields as a mapping of variables to section points.")
    selection = {}
    for variable, points in selected.items():
        selection[variable] = tuple(points)
        seen = set()
        for point in selection[variable]:
            validate(variable, point)
            if point in seen:
                raise ValueError(f"Duplicate shell output field {variable}_SP{point}.")
            seen.add(point)
    return selection


def complete_shell_result(step, fields, layer_info, *, time, spatial, output, metadata, strict_output):
    from .. import results

    result = results.SimulationResult(step.name)
    result.metadata["step"] = step.summary()
    if spatial:
        from ._shell_points import tool_frame
        result.metadata["spatial_contact"] = tool_frame(step)
    units = step.model.unit_system
    for field in fields:
        name = field.name
        if name in layer_info:
            info = layer_info[name]
            unit = "1" if info["variable"] == "equivalent_plastic_strain" else None
            result.add_field(name, field, location="cells", unit=unit, processing=info)
        else:
            # The assembly recycles the two display buffers between steps.
            owned = field.copy()
            owned.name = name
            displacement = name == "U"
            result.add_field(name, owned, location="nodes" if displacement else "cells",
                unit=(units.length if units is not None else None) if displacement else "rad",
                processing={"method": "nodal_interpolation" if displacement else "cell_centre_interpolation",
                            "source_field": "displacement" if displacement else "rotation"})
    return results.complete_result(step, result, output=output, metadata=metadata,
        strict_output=strict_output, time=time)
