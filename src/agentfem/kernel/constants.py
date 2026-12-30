# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Internal constant helpers using AgentFEM scalar-type policy."""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem
from dolfinx import default_scalar_type


def constant(domain_or_field, value):
    """Create a scalar or vector DOLFINx constant."""

    domain = domain_of(domain_or_field)
    if np.isscalar(value):
        return scalar_constant(domain, value)
    return vector_constant(domain, value)


def scalar_constant(domain_or_field, value=0.0):
    """Create a scalar constant using the active DOLFINx scalar type."""

    return fem.Constant(domain_of(domain_or_field), default_scalar_type(value))


def scalar_value(value):
    """Convert a scalar to the active DOLFINx scalar type."""

    return default_scalar_type(value)


def vector_constant(domain_or_field, values):
    """Create a vector constant using the active DOLFINx scalar type."""

    data = np.asarray(values, dtype=default_scalar_type)
    return fem.Constant(domain_of(domain_or_field), data)


def domain_of(domain_or_field):
    """Return the mesh/domain from a domain, region, function, or unknown field."""

    if hasattr(domain_or_field, "domain"):
        return domain_or_field.domain
    if hasattr(domain_or_field, "value"):
        return domain_or_field.value.function_space.mesh
    if hasattr(domain_or_field, "space"):
        return domain_or_field.space.mesh
    if hasattr(domain_or_field, "function_space"):
        return domain_or_field.function_space.mesh
    if hasattr(domain_or_field, "mesh"):
        return domain_or_field.mesh
    return domain_or_field


def _affine_traction(value, test):
    """Lower literal b + A x to two live coefficients, without sampling the load."""
    from dolfinx import has_petsc
    from ufl import classes as c

    if (has_petsc or getattr(test, "ufl_shape", None) != (2,)
            or not isinstance(value, ufl.core.expr.Expr) or value.ufl_shape != (2,)
            or value.ufl_free_indices):
        return value
    # UFL represents a vector subtest as indexed components of the
    # parent Argument. Only lift the intact leading vector, never a
    # reordered trace, weighted test or a pressure component.
    args = ufl.algorithms.analysis.extract_arguments(test)
    if len(args) != 1:
        return value
    arg = args[0]
    space = arg.ufl_function_space()
    if not isinstance(space, fem.FunctionSpace):
        return value
    domain, element = space.mesh, space.ufl_element()
    degrees = (1,)
    if test != arg:
        parts = element.sub_elements
        if (len(parts) != 2 or parts[0].reference_value_shape != (2,)
                or parts[1].reference_value_shape != () or parts[1].family_name != "P"
                or parts[1].embedded_superdegree != 1 or parts[1].discontinuous
                or test != ufl.split(arg)[0]):
            return value
        element, degrees = parts[0], (1, 2)
    if (domain.geometry.dim != 2 or domain.topology.cell_name() != "triangle"
            or domain.ufl_domain().ufl_coordinate_element().embedded_superdegree != 1
            or element.family_name != "P" or element.embedded_superdegree not in degrees
            or element.discontinuous):
        return value

    # Expand vector component indices only for literal arithmetic. In
    # particular, never freeze a field, live constant or piecewise load.
    literal = (c.FloatValue, c.IntValue, c.Zero)
    allowed = (*literal, c.SpatialCoordinate, c.Indexed, c.MultiIndex,
               c.ListTensor, c.ComponentTensor, c.Sum, c.Product)
    if any(not isinstance(node, allowed) for node in ufl.corealg.traversal.unique_pre_traversal(value)):
        return value
    x = ufl.SpatialCoordinate(domain)
    basis = np.eye(3)  # coefficients of (1, x, y)

    def row(term):
        if isinstance(term, literal):
            return float(term) * basis[0]
        if isinstance(term, c.Indexed) and term.ufl_operands[0] == x:
            axis, = term.ufl_operands[1]
            return basis[1 + int(axis)]
        if isinstance(term, c.Sum):
            a, b = map(row, term.ufl_operands)
            return None if a is None or b is None else a + b
        if isinstance(term, c.Product) and isinstance(term.ufl_operands[0], literal):
            factor, other = term.ufl_operands
            data = row(other)
            return None if data is None else float(factor) * data
        return None

    rows = [row(ufl.algorithms.expand_indices(value[i])) for i in range(2)]
    if any(item is None for item in rows):
        return value
    coefficients = np.stack(rows)
    if not np.isfinite(coefficients).all() or not coefficients[:, 1:].any():
        return value
    offset = constant(domain, coefficients[:, 0].copy())
    slope = constant(domain, coefficients[:, 1:].copy())
    return offset + ufl.dot(slope, x)
