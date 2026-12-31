# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Read point values without interpolation, sorting or trace averaging."""

from .._nodal_layout import nodal_arrays
from .core import FieldResult


def nodal_values(field):
    """Copy owned coordinates and values as (nodes, dimension) and (nodes, components).

    Supply a live continuous scalar or blocked vector field, a nodal
    FieldResult, or an explicit subfield of a mixed function. Scalars have one column.
    Rows follow local DOF order (collapsed order for subfields); ghost rows
    are omitted and coincident nodes are not merged.
    """
    if isinstance(field, FieldResult):
        if field.location != "nodes":
            raise ValueError("A nodal observation requires a result located at nodes.")
        field = field.field
    return nodal_arrays(field)
