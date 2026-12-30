# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Common UFL form building blocks."""

from __future__ import annotations

import ufl

from . import fields as field_api


def _shared_domains(form):
    """Use one DOLFINx domain table per measure, not one marker namespace per model.

    Independent regions can both use tag 1. Rebind each integral by its own
    entities, keeping additive sources separate even when their supports overlap.
    """
    from dolfinx import fem
    from dolfinx.fem.forms import get_integration_domains
    from .mesh._tags import check_tags

    if not isinstance(form, ufl.Form):
        return form
    integrals = form.integrals()
    replacements = {}
    for kind in ("cell", "exterior_facet", "interior_facet"):
        group = [i for i in integrals if i.integral_type() == kind]
        # Even a single tag table can belong to a different mesh. DOLFINx
        # also accepts explicit integration-domain lists (not MeshTags).
        for item in group:
            tags, marker = item.subdomain_data(), item.subdomain_id()
            if marker == "everywhere" or tags is None or isinstance(tags, list):
                continue
            topology = item.ufl_domain().ufl_cargo().topology
            dim = topology.dim if kind == "cell" else topology.dim - 1
            check_tags(tags, topology, dim, marker)
        if len({id(i.subdomain_data()) for i in group}) <= 1:
            continue
        if kind == "interior_facet":
            raise ValueError("Expected one common tag table for interior facets.")
        table = []
        for item in group:
            tags, marker = item.subdomain_data(), item.subdomain_id()
            if marker != "everywhere":
                if not isinstance(marker, int) or tags is None or isinstance(tags, list):
                    raise ValueError(f"Expected individual {kind.replace('_', ' ')} tags on the solution mesh.")
                (_, entities), = get_integration_domains(getattr(fem.IntegralType, kind), tags, [marker])
                marker = len(table) + 1
                table.append((marker, entities))
            replacements[id(item)] = (marker, table)
    if not replacements:
        return form
    return ufl.Form([
        i.reconstruct(subdomain_id=replacements[id(i)][0], subdomain_data=replacements[id(i)][1])
        if id(i) in replacements else i for i in integrals
    ])


def _tet15_templates(space):
    """Only these exact two operators use the certified Tet15 basis."""
    from dolfinx import fem
    from . import studies
    from .constitutive.elasticity import isotropic_elastic
    from .operators.elasticity import internal_force_vector, stiffness_operator

    test = ufl.TestFunction(space)
    study = studies.static_solid(dimension=3)
    material = isotropic_elastic(young=1., poisson=.25, density=1.)
    return {
        "stiffness": stiffness_operator(ufl.TrialFunction(space), test, material, study=study).expression,
        "internal_force": internal_force_vector(fem.Function(space), test, material, study=study).expression,
    }


def _operator_signature(form):
    """Resolve only certified custom bases; never guess by shape or rank.

    Basix's custom element signature includes computed floating-point
    coefficients. Compare the complete UFL expression to the exact local
    template; the basis itself is verified against independent polynomials.
    Keep the original expression for both FFCx and create_form.
    """
    from dolfinx import fem

    key = form.signature()
    args = form.arguments()
    if not args:
        return key
    space = args[0].ufl_function_space()
    if (not isinstance(space, fem.FunctionSpace)
            or space.mesh.topology.cell_name() != "tetrahedron"
            or space.mesh.geometry.dim != 3 or space.ufl_element().reference_value_shape != (3,)):
        return key
    from .elements.tet15_mass import is_tet15_space
    if not is_tet15_space(space):
        return key
    import basix.ufl
    coordinate = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,),
                                    lagrange_variant=basix.LagrangeVariant.gll_warped)
    if space.mesh.ufl_domain().ufl_coordinate_element() != coordinate:
        return key
    for name, template in _tet15_templates(space).items():
        if key == template.signature():
            return "tet15-p2-enriched-v1:" + name
    return key


def _gradient_product(integrand, measure):
    """Integrate two first derivatives without underintegrating prism modes."""
    form = integrand * measure
    # Pk(triangle) x Pk(interval): differentiation leaves the other factor
    # untouched. UFL 2026.1 discounts one degree per gradient on prisms.
    # Restore both, retaining the coefficient degree and any user-set rule.
    updated = None
    for index, integral in enumerate(form.integrals()):
        metadata = integral.metadata()
        if (integral.integral_type() == "cell"
                and integral.ufl_domain().ufl_cell().cellname == "prism"
                # Leave higher-order geometry to FFCx: its Jacobian terms
                # can demand a higher degree than the untransformed form.
                and integral.ufl_domain().ufl_coordinate_element().embedded_superdegree == 1
                and metadata.get("quadrature_degree", -1) < 0
                and metadata.get("quadrature_rule", "default") == "default"):
            expanded = ufl.algorithms.expand_derivatives(integral.integrand())
            degree = ufl.algorithms.estimate_total_polynomial_degree(expanded)
            if updated is None:
                updated = list(form.integrals())
            updated[index] = integral.reconstruct(
                metadata={**metadata, "quadrature_degree": degree + 2})
    return ufl.Form(updated) if updated is not None else form


def stiffness_form(stress, strain_test, measure=ufl.dx):
    """Internal stiffness/virtual-work form, ``sigma : epsilon(test)``."""

    return _gradient_product(ufl.inner(stress, strain_test), measure)


def _material_gradient(field):
    """Embed in-plane reference gradients in a 3D material point."""
    g = ufl.grad(field)
    if g.ufl_shape == (2, 2):
        return ufl.as_matrix(((g[0, 0], g[0, 1], 0), (g[1, 0], g[1, 1], 0), (0, 0, 0)))
    return g


def _material_equilibrium(stress, tangent, test_strain, trial_strain, measure, weight=1.):
    """Virtual work and its linearization for a live integration-point response."""
    i, j, k, l = ufl.indices(4)
    action = ufl.as_tensor(tangent[i, j, k, l] * trial_strain[k, l], (i, j))
    return (weight * ufl.inner(stress, test_strain) * measure,
            weight * ufl.inner(action, test_strain) * measure)


def _j2_tangent_form(z, bulk, test, trial, measure, weight=1.):
    """Contract a symmetric isotropic radial-return tangent without materializing C."""
    n = ufl.as_matrix(((z[0], z[5], z[4]), (z[5], z[1], z[3]), (z[4], z[3], z[2])))
    volume = ufl.tr(trial) * ufl.tr(test)
    shear = ufl.inner(trial, test) - volume / 3
    radial = ufl.inner(n, trial) * ufl.inner(n, test)
    return weight * (bulk * volume + z[6] * shear - z[7] * radial) * measure


def _live_scalar(value, trial):
    # Keep numeric parameters live on the precompiled path so different
    # loads and material values can share a kernel.
    if isinstance(value, (int, float)):
        from dolfinx import fem, has_petsc
        if not has_petsc:
            domain = ufl.domain.extract_unique_domain(trial)
            if domain is not None and domain.ufl_cargo() is not None:
                return fem.Constant(domain, float(value))
    return value


def mass_form(density, trial_function, test_function, measure=ufl.dx):
    """Consistent mass form, ``rho * trial . test``."""

    trial_function = field_api.unwrap(trial_function)
    density = _live_scalar(density, trial_function)
    return ufl.inner(density * trial_function, test_function) * measure


def damping_form(coefficient, trial_function, test_function, measure=ufl.dx):
    """Viscous damping form, ``c * trial . test``."""

    trial_function = field_api.unwrap(trial_function)
    coefficient = _live_scalar(coefficient, trial_function)
    return ufl.inner(coefficient * trial_function, test_function) * measure


def diffusion_form(conductivity, trial_function, test_function, measure=ufl.dx):
    """Diffusion/conduction form, ``k * grad(trial) . grad(test)``."""

    trial_function = field_api.unwrap(trial_function)
    integrand = conductivity * ufl.inner(ufl.grad(trial_function), ufl.grad(test_function))
    return _gradient_product(integrand, measure)


def inertial_form(density, acceleration, test_function, measure=ufl.dx):
    """Inertial virtual-work form, ``rho * acceleration . test``."""

    acceleration = field_api.unwrap(acceleration)
    return ufl.inner(density * acceleration, test_function) * measure


def _load_integrand(value, test_function):
    value = field_api.unwrap(value)
    if isinstance(value, ufl.constantvalue.Zero):
        # Unbound loads acquire their mesh only when the test field is known.
        import numpy as np
        from .kernel.constants import constant

        if value.ufl_free_indices or value.ufl_shape != test_function.ufl_shape:
            raise ValueError("AFM-LOAD-SHAPE: zero load must match the test field.")
        value = constant(ufl.domain.extract_unique_domain(test_function), np.zeros(value.ufl_shape))
    if _is_scalar(test_function):
        return value * test_function
    return ufl.inner(value, test_function)


def body_load_form(force, test_function, measure=ufl.dx):
    """Body-force/source virtual-work form, ``force . test``."""

    return _load_integrand(force, test_function) * measure


def boundary_load_form(load, test_function, measure):
    """Boundary flux/traction virtual-work form, ``load . test``."""

    if isinstance(measure, ufl.Measure) and measure.integral_type() == "exterior_facet":
        from .kernel.constants import _affine_traction
        load = _affine_traction(load, test_function)
    return _load_integrand(load, test_function) * measure


def scalar_flux_form(flux, test_function, measure):
    """Scalar flux weak form, ``flux * test`` on a boundary or domain measure."""

    flux = field_api.unwrap(flux)
    return flux * test_function * measure


def robin_form(coefficient, trial_function, test_function, measure):
    """Robin/impedance bilinear form, ``coefficient * trial * test``."""

    trial_function = field_api.unwrap(trial_function)
    return coefficient * ufl.inner(trial_function, test_function) * measure


def internal_virtual_work(stress, strain_test):
    """Compatibility wrapper for ``stiffness_form``."""

    return stiffness_form(stress, strain_test)


def inertial_virtual_work(density, acceleration, test_function):
    """Compatibility wrapper for ``inertial_form``."""

    return inertial_form(density, acceleration, test_function)


def body_force_virtual_work(force, test_function, measure=ufl.dx):
    """Compatibility wrapper for ``body_load_form``."""

    return body_load_form(force, test_function, measure)


def boundary_flux_virtual_work(flux, test_function, ds_measure):
    """Compatibility wrapper for ``boundary_load_form``."""

    return boundary_load_form(flux, test_function, ds_measure)


def _is_scalar(expression) -> bool:
    return getattr(expression, "ufl_shape", ()) == ()
