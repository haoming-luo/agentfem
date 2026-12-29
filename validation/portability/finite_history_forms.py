# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Material-independent Piola equilibrium kernels for the shared pack builder."""

from dolfinx import fem
import numpy as np
import ufl

from agentfem import forms
from agentfem.constitutive.material_driver import MaterialQuadratureResponse
from agentfem.constitutive.user_material import MaterialStateSchema, MaterialStateVariable


def finite_history_forms(domain, degree):
    dim = domain.geometry.dim
    space = fem.functionspace(domain, ("Lagrange", degree, (dim,)))
    displacement = fem.Function(space)
    test, trial = ufl.TestFunction(space), ufl.TrialFunction(space)
    schema = MaterialStateSchema("state", (MaterialStateVariable("state"),))
    response = MaterialQuadratureResponse.create(domain, schema, degree=2)
    weight = fem.Constant(domain, 1.)
    yield from forms._material_equilibrium(
        response.first_piola_stress.function, response.tangent.function,
        forms._material_gradient(test), forms._material_gradient(trial),
        response.measure, weight,
    )
    points = response.first_piola_stress.points
    for expression in (ufl.Identity(3) + forms._material_gradient(displacement),
                       ufl.SpatialCoordinate(domain), ufl.JacobianDeterminant(domain)):
        yield expression, points
    load, factor = fem.Constant(domain, np.ones(dim)), fem.Constant(domain, 1.)
    yield -((weight * factor) * forms.boundary_load_form(load, test, ufl.ds(1)))
    yield -((weight * factor) * forms.body_load_form(load, test))
