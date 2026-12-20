# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Installed kernels for finite-strain equilibrium, diagnostics and observations."""

import basix
from dolfinx import fem
import numpy as np
import ufl

from agentfem.constitutive import hyperelasticity as law


def finite_strain_forms(domain, degree, physics="neo_hookean"):
    dim = domain.geometry.dim
    space = fem.functionspace(domain, ("Lagrange", degree, (dim,)))
    u = fem.Function(space)
    material = (law.SaintVenantKirchhoffProperties(young=1., poisson=.25, plane_stress=True)
                if physics == "stvk" else law.neo_hookean(young=1., poisson=.25))
    residual = law.internal_virtual_work(u, ufl.TestFunction(space), material)
    yield residual
    yield law.tangent(residual, u)
    if dim == 2 and degree == 2:
        from agentfem import forms
        from agentfem.kernel._local_gradient import LocalTranslation
        yield ufl.replace(residual, {u: LocalTranslation(u).field})
        load = forms.boundary_load_form(fem.Constant(domain, np.ones(dim)),
                                        ufl.TestFunction(space), ufl.ds(1))
        external = -(fem.Constant(domain, 1.) * load)
        yield external
        yield law.tangent(external, u)
    F = law.deformation_gradient(u)
    J = ufl.det(F)
    energy = law.strain_energy_density(u, material)
    dx = ufl.dx(domain=domain)
    yield 1. * dx
    yield J * dx
    yield energy * dx
    for index in np.ndindex(F.ufl_shape):
        yield F[index] * dx
    ds = ufl.ds(1, domain=domain)
    yield 1. * ds
    for axis in range(dim):
        yield u[axis] * ds
    for order in (4, 8):
        points, _ = basix.make_quadrature(domain.basix_cell(), order)
        yield J, points
        if physics == "stvk":
            from agentfem.constitutive.geometric_elasticity import thickness_squared
            yield thickness_squared(F, material), points
    points = fem.functionspace(domain, ("DG", 0)).element.interpolation_points
    stress = law.cauchy_stress(u, material)
    deviator = stress - ufl.tr(stress) / 3. * ufl.Identity(dim)
    for field in (F, J, law.first_piola(u, material), stress, energy,
                  law.green_lagrange_strain(u), ufl.sqrt(1.5 * ufl.inner(deviator, deviator))):
        yield field, points
