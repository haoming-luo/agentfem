# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Vector boundary data and integration-point kinematics for affine solids."""

import numpy as np
import ufl
from dolfinx import fem

from agentfem import elements, fields, forms


def affine_traction(domain, test):
    """Shared boundary data for standalone and mixed displacement traces."""
    dim = domain.geometry.dim
    x = ufl.SpatialCoordinate(domain)
    offset = fem.Constant(domain, np.zeros(dim))
    slope = fem.Constant(domain, np.zeros((dim, dim)))
    return forms.boundary_load_form(offset + ufl.dot(slope, x), test, ufl.ds(1))


def affine_trace_forms(domain, degree):
    """Keep intercept, slope and nodal tractions live; never sample a user load."""
    u = fields.displacement(domain, degree=degree)
    x = ufl.SpatialCoordinate(domain)
    yield affine_traction(domain, u.test)
    yield forms.boundary_load_form(fem.Function(u.space), u.test, ufl.ds(1))

    points, _ = elements.reference_quadrature(
        domain.basix_cell().name, {"quadrature_degree": degree})
    yield x, points
    yield ufl.div(u.value), points
