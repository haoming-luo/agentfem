# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a target-specific FFCx pack on a compiler host, never in a case."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import dolfinx
from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import ufl

from agentfem import elements, forms, operators, studies
from agentfem.constitutive import elasticity
from agentfem.backends._compiled_forms import CATALOG, PLANE, identity, signature, expression_key
from agentfem.operators.elasticity import internal_force_vector, stiffness_operator
from agentfem.results.projection import _projection_forms, _small_strain_expressions


def heat_forms(domain, *, transient, degree=1):
    space = fem.functionspace(domain, ("Lagrange", degree))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    k, h, ambient = (fem.Constant(domain, 1.) for _ in range(3))
    yield forms.diffusion_form(k, u, v)
    yield forms.robin_form(h, u, v, ufl.ds(1))
    yield forms.scalar_flux_form(h * ambient, v, ufl.ds(1))
    yield forms.boundary_load_form(h, v, ufl.ds(1))
    yield forms.body_load_form(k, v)
    if transient:
        capacity = forms.mass_form(fem.Constant(domain, 1.), u, v)
        inverse_dt = fem.Constant(domain, 1.)
        yield capacity
        yield inverse_dt * capacity
        yield inverse_dt * ufl.action(capacity, fem.Function(space))


def elastic_forms(domain, degree):
    dim = domain.geometry.dim
    space = fem.functionspace(domain, ("Lagrange", degree, (dim,)))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    load = fem.Constant(domain, np.ones(dim))
    yield forms.boundary_load_form(load, v, ufl.ds(1))
    yield forms.body_load_form(load, v)
    yield forms.mass_form(fem.Constant(domain, 1.), u, v)
    material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
    for assumption in (("plane_strain", "plane_stress") if dim == 2 else (None,)):
        study = studies.static_solid(dimension=dim, assumption=assumption)
        yield stiffness_operator(u, v, material, study=study).expression
        reference = fem.Function(space)
        stress = elasticity.stress(reference, material, study=study)
        yield operators.geometric_stiffness(reference, stress).expression
        fields = _small_strain_expressions(reference, material, study=study)
        for name, expression in fields.items():
            lhs, rhs, _ = _projection_forms(
                [(expression, ufl.dx(domain=domain))], domain=domain,
                family="DG", degree=0, name=name,
            )
            yield lhs
            yield rhs


def periodic_forms(domain, degree):
    from agentfem.mechanics.homogenization import _cell_response
    dim = domain.geometry.dim
    w = fem.Function(fem.functionspace(domain, ("Lagrange", degree, (dim,))))
    # Preserve runtime coefficient order for UFL's canonical numbering.
    probe = fem.Constant(domain, np.zeros((dim, dim)))
    macro = fem.Constant(domain, np.zeros((dim, dim)))
    cell = ufl.dx(domain=domain)
    side = ufl.ds(1, domain=domain)
    yield 1. * cell
    yield 1. * side
    for i in range(dim):
        yield w[i] * side
    material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
    for assumption in (("plane_strain", "plane_stress") if dim == 2 else (None,)):
        study = studies.static_solid(dimension=dim, assumption=assumption)
        load, stress, work = _cell_response(w, macro, material, study, cell)
        yield load
        yield ufl.inner(stress, probe) * cell
        yield work


def material_forms(domain, degree):
    from agentfem.constitutive.quadrature import J2QuadratureState
    space = fem.functionspace(domain, ("Lagrange", degree, (3,)))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    # Match the Step's coefficient ordering: user displacement before state.
    strain = elasticity.strain(fem.Function(space))
    state = J2QuadratureState.create(domain, degree=2)
    stress = state.stress.function
    yield from forms._material_equilibrium(
        stress, state.tangent.function, elasticity.strain(v), elasticity.strain(u), state.measure)
    yield .5 * ufl.inner(stress, strain - state.plastic_strain.function) * state.measure
    yield state.equivalent_plastic_strain.function * state.measure
    for expr in (strain, ufl.SpatialCoordinate(domain), ufl.JacobianDeterminant(domain)):
        yield expr, state.stress.points
    load = fem.Constant(domain, np.ones(3))
    factor = fem.Constant(domain, 1.)
    yield -(factor * forms.boundary_load_form(load, v, ufl.ds(1)))
    yield -(factor * forms.body_load_form(load, v))
    return state


def history_forms(domain, degree, physics):
    from agentfem import fields
    from agentfem.constitutive.quadrature import QuadratureField

    state = yield from material_forms(domain, degree)
    V = fem.functionspace(domain, ("Lagrange", degree, (3,)))
    test = ufl.TestFunction(V)
    load = fem.Constant(domain, np.ones(3))
    yield forms.boundary_load_form(load, test, ufl.ds(1))
    yield forms.body_load_form(load, test)
    # Preserve the procedure's UFL coefficient order: new T, old T, heat source.
    target = fields.temperature(domain, degree=degree)
    old = fem.Function(target.space)
    scalar = QuadratureField.create(domain, name="power", degree=2, value_shape=())
    yield target.value, scalar.points
    if physics == "maxwell":
        return
    measure = state.measure
    scratch = fem.Function(state.stress.function.function_space)
    yield ufl.inner(state.stress.function, scratch) * measure
    if physics == "creep_heat":
        from agentfem.mechanics._creep_heat import _heat_forms
        dx = ufl.Measure("dx", domain=domain)
        yield fem.Constant(domain, 1.) * dx
        for field in (target.value, fem.Function(V)):
            delta = field - fem.Function(field.function_space)
            yield ufl.inner(delta, delta) * dx
            yield ufl.inner(field, field) * dx
        dt = fem.Constant(domain, 1.)
        extra = fem.Function(scalar.function.function_space)
        for power in (scalar.function, scalar.function + extra):
            for key, expr in _heat_forms(target, old, power, dt, 1., 1., measure).items():
                if key in {"matrix", "rhs"}:
                    for integral in expr.integrals():
                        yield ufl.Form([integral])
                else:
                    yield expr


def axisymmetric_forms(domain, degree):
    """Full-revolution weighting for the elastic predictor and history solve."""
    from agentfem import _axisymmetric, fields, mesh as geometry, models
    from agentfem.constitutive.quadrature import CreepQuadratureState, QuadratureField

    study = studies.static_solid(dimension=2, assumption="axisymmetric")
    model = models.create(study=study, mesh=domain)
    u = model.field(fields.displacement(domain, degree=degree))
    elastic = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
    model.pressure(1., on=geometry.face(domain, axis="x", value=1., tag=1))
    load = model.external_force(u).expression
    yield load
    yield stiffness_operator(u, elastic, study=study).expression
    factor = fem.Constant(domain, 1.)
    yield -(factor * load)
    order = 2*degree
    state = CreepQuadratureState.create(domain, degree=order)
    weight = _axisymmetric.integration_weight(u.value, study)
    stress = state.stress.function
    yield from forms._material_equilibrium(
        stress, state.tangent.function, elasticity.strain(u.test, study=study),
        elasticity.strain(u.trial, study=study), state.measure, weight)
    for expression in (elasticity.strain(u.value, study=study), ufl.SpatialCoordinate(domain),
                       ufl.JacobianDeterminant(domain)):
        yield expression, state.stress.points
    scratch = fem.Function(stress.function_space)
    energy = QuadratureField.create(domain, name="energy", degree=order, value_shape=())
    yield weight * ufl.inner(stress, scratch) * state.measure
    yield weight * energy.function * state.measure


def reaction_forms(domain, degree):
    from agentfem.backends._newton import automatic_tangent

    space = fem.functionspace(domain, ("Lagrange", degree))
    u, v = fem.Function(space), ufl.TestFunction(space)
    k, a, q = (fem.Constant(domain, 1.) for _ in range(3))
    residual = (forms.diffusion_form(k, u, v) + a * u**3 * v * ufl.dx
                - forms.body_load_form(q, v))
    for form in (residual, automatic_tangent(residual, u)):
        for integral in form.integrals():
            yield ufl.Form([integral])


def kernels(physics, cells, degree):
    if physics in {"linear_shell", "shell_gradient", "shell_equilibrium", "curved_solid"}:
        if __package__:
            from .structural_forms import surface_forms, curved_domain, thermal_forms, section_forms
        else:
            from structural_forms import surface_forms, curved_domain, thermal_forms, section_forms
        if physics == "linear_shell":
            yield from surface_forms()
        elif physics in {"shell_gradient", "shell_equilibrium"}:
            yield from section_forms(equilibrium=physics == "shell_equilibrium")
        else:
            domain = curved_domain()
            yield from heat_forms(domain, transient=False, degree=degree)
            yield from elastic_forms(domain, degree)
            yield from thermal_forms(domain, degree)
        return
    for cell in cells:
        factory = mesh.create_unit_square if cell in PLANE else mesh.create_unit_cube
        shape = (1, 1) if cell in PLANE else (1, 1, 1)
        domain = factory(MPI.COMM_SELF, *shape, cell_type=mesh.CellType[cell])
        if physics == "elasticity":
            yield from elastic_forms(domain, degree)
        elif physics == "tet15_elasticity":
            space = fem.functionspace(domain, elements.tet15_mass_lumped())
            test = ufl.TestFunction(space)
            study = studies.static_solid(dimension=3)
            material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
            yield stiffness_operator(ufl.TrialFunction(space), test, material, study=study).expression
            yield internal_force_vector(fem.Function(space), test, material, study=study).expression
        elif physics == "small_strain_j2":
            yield from material_forms(domain, degree)
        elif physics in {"creep", "maxwell", "creep_heat"}:
            yield from history_forms(domain, degree, physics)
        elif physics == "periodic_elasticity":
            yield from periodic_forms(domain, degree)
        elif physics == "axisymmetric_creep":
            yield from axisymmetric_forms(domain, degree)
        elif physics == "finite_history":
            if __package__:
                from .finite_history_forms import finite_history_forms
            else:
                from finite_history_forms import finite_history_forms
            yield from finite_history_forms(domain, degree)
        elif physics in {"neo_hookean", "stvk"}:
            if __package__:
                from .finite_strain_forms import finite_strain_forms
            else:
                from finite_strain_forms import finite_strain_forms
            yield from finite_strain_forms(domain, degree, physics)
        elif physics == "reaction_diffusion":
            yield from reaction_forms(domain, degree)
        else:
            yield from heat_forms(domain, transient=physics == "transient_heat")


def build(destination, cache):
    destination.mkdir(parents=True, exist_ok=False)
    entries = {}
    groups = {}
    for scope, spec in CATALOG.items():
        keys = set()
        for expr in kernels(*spec):
            if isinstance(expr, tuple):
                normalized, key = expr, expression_key(*expr)
            else:
                normalized, _ = signature(expr)
                key = normalized.signature()
            keys.add(key)
            if key in entries:
                continue
            _, module, _ = dolfinx.jit.ffcx_jit(
                MPI.COMM_SELF, normalized, form_compiler_options={"scalar_type": np.float64},
                jit_options={"cache_dir": cache})
            symbol, = [s for s in dir(module.lib) if s.startswith(("form_", "expression_"))]
            binary = Path(shutil.copy(module.__file__, destination))
            entries[key] = {
                "module": module.__name__, "symbol": symbol,
                "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            }
        groups[scope] = sorted(keys)
    record = {"runtime": identity(), "forms": entries, "groups": groups}
    (destination / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if dolfinx.has_petsc:
        # Development control on a PETSc host. Windows builds use their real runtime.
        from unittest.mock import patch
        with patch.object(dolfinx, "has_petsc", False):
            build(args.destination, args.cache)
    else:
        build(args.destination, args.cache)
