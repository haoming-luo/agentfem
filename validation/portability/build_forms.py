# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a target-specific FFCx pack on a compiler host, never in a case."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import dolfinx
from dolfinx import fem, mesh
from mpi4py import MPI
import numpy as np
import ufl

from agentfem import elements, forms, operators, studies
from agentfem.constitutive import elasticity
from agentfem.backends._compiled_forms import (
    CATALOG, EXTRA, PLANE, expression_key, identity, signature,
)
from agentfem.backends._form_pack import binding_digest, index_bindings
from agentfem.backends._form_builder import compile_batches
from agentfem.backends.precompiled import problem_integrals as problem_integrals, _integrals
from agentfem.operators.elasticity import stiffness_operator
from agentfem.results.projection import _projection_forms, _small_strain_expressions


if __package__:
    from . import structural_forms as _structure
    from .finite_history_forms import finite_history_forms
    from .affine_trace_forms import affine_trace_forms, affine_traction
    from .thermal_block_forms import thermal_skin_forms, thermal_volume_forms, volume_domain
    from .finite_strain_forms import finite_strain_forms as _finite_strain
else:
    import structural_forms as _structure
    from finite_history_forms import finite_history_forms
    from affine_trace_forms import affine_trace_forms, affine_traction
    from thermal_block_forms import thermal_skin_forms, thermal_volume_forms, volume_domain
    from finite_strain_forms import finite_strain_forms as _finite_strain


def heat_forms(domain, degree, *, transient=False):
    space = fem.functionspace(domain, ("Lagrange", degree))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    k, h, ambient = (fem.Constant(domain, 1.) for _ in range(3))
    yield forms.diffusion_form(k, u, v)
    yield forms.robin_form(h, u, v, ufl.ds(1))
    yield forms.scalar_flux_form(h * ambient, v, ufl.ds(1))
    yield forms.boundary_load_form(h, v, ufl.ds(1))
    yield forms.body_load_form(k, v)
    if not transient:
        yield from orthotropic_heat_forms(domain, degree)
    if transient:
        capacity = forms.mass_form(fem.Constant(domain, 1.), u, v)
        inverse_dt = fem.Constant(domain, 1.)
        yield capacity
        yield inverse_dt * capacity
        yield inverse_dt * ufl.action(capacity, fem.Function(space))


def orthotropic_heat_forms(domain, degree):
    from agentfem import fields, materials
    dim = domain.geometry.dim
    frame = materials.MaterialFrame("axes", np.eye(dim))
    T = fields.temperature(domain, degree=degree)
    yield operators.orthotropic_conduction(T, conductivity=np.ones(dim), frame=frame).expression
    yield operators.heat_source_vector(fem.Function(T.space), T).expression


def elasticity_forms(domain, degree):
    dim = domain.geometry.dim
    space = fem.functionspace(domain, ("Lagrange", degree, (dim,)))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    load = fem.Constant(domain, np.ones(dim))
    yield forms.boundary_load_form(load, v, ufl.ds(1))
    yield forms.body_load_form(load, v)
    yield forms.mass_form(fem.Constant(domain, 1.), u, v)
    material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
    if (dim == 2 and domain.ufl_domain().ufl_coordinate_element().embedded_superdegree == 1):
        from agentfem import fields
        plane = studies.static_solid(dimension=2, assumption="plane_strain")
        if domain.topology.cell_name() == "triangle":
            pair = fields.displacement_pressure(domain, pressure_family="CG",
                                                displacement_degree=degree, pressure_degree=1)
            # The serial assembler binds one integral at a time. The P1/P1
            # pressure projection contains two different quadrature rules.
            stiffness = operators.mixed_elastic_stiffness(pair, material, study=plane)
            yield stiffness.expression  # direct operator compilation still binds the whole form
            if len(stiffness.expression.integrals()) > 1:
                yield from (ufl.Form([i]) for i in stiffness.expression.integrals())
            yield affine_traction(domain, pair.displacement.test)
            yield forms.boundary_load_form(load, pair.displacement.test, ufl.ds(1))
            yield forms.body_load_form(load, pair.displacement.test)
        if degree == 2:
            option = ({"degree": 2} if domain.topology.cell_name() == "triangle"
                      else {"element": elements.quad8_displacement_element()})
            field = fields.displacement(domain, **option)
            yield operators.elastic_stiffness(
                field, material, study=plane, mean_dilatation="in_plane").expression
    if (degree == 1 and domain.topology.cell_name() == "quadrilateral"
            and domain.ufl_domain().ufl_coordinate_element().embedded_superdegree == 1):
        from agentfem import fields
        yield operators.elastic_stiffness(
            fields.displacement(domain), material, mean_dilatation=True,
            study=studies.static_solid(dimension=2, assumption="plane_strain")).expression
    if (degree == 1 and domain.topology.cell_name() == "hexahedron"
            and domain.ufl_domain().ufl_coordinate_element().embedded_superdegree == 1):
        from agentfem import fields
        solid = fields.displacement(domain)
        for axis in range(3):
            yield operators.solid_shell_stiffness(solid, material, thickness_axis=axis).expression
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


def periodic_elasticity_forms(domain, degree):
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


def small_strain_j2_forms(domain, degree):
    from agentfem.constitutive.quadrature import J2QuadratureState
    space = fem.functionspace(domain, ("Lagrange", degree, (3,)))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    # Match the Step's coefficient ordering: user displacement before state.
    strain = elasticity.strain(fem.Function(space))
    state = J2QuadratureState.create(domain, degree=2)
    stress = state.stress.function
    yield from forms._material_equilibrium(
        stress, state.tangent.function, elasticity.strain(v), elasticity.strain(u), state.measure)
    # Keep the dense signature for history laws. K is live, never baked into the pack.
    from agentfem.constitutive.quadrature import _FactoredJ2Tangent
    tangent = _FactoredJ2Tangent(domain, degree=2, scheme="default")
    yield forms._j2_tangent_form(tangent.factors.function, tangent.bulk,
                                 elasticity.strain(v), elasticity.strain(u), state.measure)
    yield .5 * ufl.inner(stress, strain - state.plastic_strain.function) * state.measure
    yield state.equivalent_plastic_strain.function * state.measure
    for expr in (strain, ufl.SpatialCoordinate(domain), ufl.JacobianDeterminant(domain)):
        yield expr, state.stress.points
    load = fem.Constant(domain, np.ones(3))
    factor = fem.Constant(domain, 1.)
    yield -(factor * forms.boundary_load_form(load, v, ufl.ds(1)))
    yield -(factor * forms.body_load_form(load, v))
    return state


def _history_forms(domain, degree, physics):
    from agentfem import fields
    from agentfem.constitutive.quadrature import QuadratureField

    state = yield from small_strain_j2_forms(domain, degree)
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


def axisymmetric_creep_forms(domain, degree):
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


def reaction_diffusion_forms(domain, degree):
    from agentfem.backends._newton import automatic_tangent

    space = fem.functionspace(domain, ("Lagrange", degree))
    u, v = fem.Function(space), ufl.TestFunction(space)
    k, a, q = (fem.Constant(domain, 1.) for _ in range(3))
    residual = (forms.diffusion_form(k, u, v) + a * u**3 * v * ufl.dx
                - forms.body_load_form(q, v))
    for form in (residual, automatic_tangent(residual, u)):
        for integral in form.integrals():
            yield ufl.Form([integral])


def tet15_elasticity_forms(domain, degree):
    space = fem.functionspace(domain, elements.tet15_mass_lumped())
    yield from forms._tet15_templates(space).values()


def hex20_elasticity_forms(domain, degree):
    """Nodal serendipity displacement on trilinear geometry, full tensor rule."""
    from agentfem.elements._quad8 import hex20_moments
    material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
    dx = ufl.dx(degree=2*degree)
    for element in (elements.hex20_displacement_element(), hex20_moments()):
        space = fem.functionspace(domain, element)
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        yield stiffness_operator(u, v, material, study=studies.static_solid(dimension=3), measure=dx).expression
        yield forms.mass_form(fem.Constant(domain, 1.), u, v, dx)


def curved_solid_forms(domain, degree):
    yield from heat_forms(domain, degree)
    yield from elasticity_forms(domain, degree)
    yield from _structure.thermal_forms(domain, degree)


transient_heat_forms = partial(heat_forms, transient=True)
creep_forms = partial(_history_forms, physics="creep")
maxwell_forms = partial(_history_forms, physics="maxwell")
creep_heat_forms = partial(_history_forms, physics="creep_heat")
neo_hookean_forms = partial(_finite_strain, physics="neo_hookean")
stvk_forms = partial(_finite_strain, physics="stvk")
linear_shell_forms = _structure.surface_forms
thermal_shell_forms = _structure.thermal_shell_forms
shell_gradient_forms = partial(_structure.section_forms, equilibrium=False)
shell_equilibrium_forms = partial(_structure.section_forms, equilibrium=True)


def factories():
    """Match each catalog family to one public <physics>_forms(domain, degree)."""
    providers = {name.removesuffix("_forms"): value for name, value in globals().items()
                 if name.endswith("_forms") and not name.startswith("_") and callable(value)}
    declared = {spec[0] for spec in CATALOG.values()}
    if providers.keys() != declared:
        raise ValueError(f"AFM-FORM-CATALOG: missing factories {sorted(declared - providers.keys())}, "
                         f"undeclared factories {sorted(providers.keys() - declared)}")
    return providers


def _domain(physics, cell):
    if physics == "curved_solid":
        return _structure.curved_domain()
    if physics == "thermal_volume":
        return volume_domain(cell)
    if physics in {"linear_shell", "thermal_shell", "shell_gradient", "shell_equilibrium", "thermal_skin"}:
        return _structure.surface_domain(cell)
    factory = mesh.create_unit_square if cell in PLANE else mesh.create_unit_cube
    shape = (1, 1) if cell in PLANE else (1, 1, 1)
    return factory(MPI.COMM_SELF, *shape, cell_type=mesh.CellType[cell])


def kernels(physics, cells, degree):
    provider = factories().get(physics)
    if provider is None or not cells or not any(
        name == physics and order == degree and set(cells) <= set(available)
        for name, available, order in CATALOG.values()
    ):
        raise ValueError(f"AFM-FORM-CATALOG: unsupported {physics=} {cells=} {degree=}")
    for cell in cells:
        found = False
        for expr in provider(_domain(physics, cell), degree):
            found = True
            yield expr
        if not found:
            raise ValueError(f"AFM-FORM-CATALOG: empty {physics=} {cell=} {degree=}")


def plan():
    """Enumerate exact runtime keys without compiling or loading binaries."""
    for scope, spec in CATALOG.items():
        for expr in kernels(*spec):
            if isinstance(expr, tuple):
                yield scope, expression_key(*expr), expr
            else:
                normalized, _ = signature(expr)
                yield scope, forms._operator_signature(normalized), normalized


def _planned_integrals(extra):
    """Append reviewed UFL integrals, never a solver or project-specific factory."""
    yield from plan()
    for key, normalized in _integrals(extra):
        yield EXTRA, key, normalized


def _batches(groups, size, extra=()):
    """Keep each physical key once. Never mix UFCx forms and expressions."""
    if size < 1:
        raise ValueError("Expected a positive batch size.")
    seen = set()
    pending = {False: {}, True: {}}
    for scope, key, expr in _planned_integrals(extra):
        if scope == EXTRA and key in seen:
            continue
        groups.setdefault(scope, set()).add(key)
        if key in seen:
            continue
        seen.add(key)
        batch = pending[isinstance(expr, tuple)]
        batch[key] = expr
        if len(batch) == size:
            pending[isinstance(expr, tuple)] = {}
            yield batch
    for batch in pending.values():
        if batch:
            yield batch


def build(destination, cache, *, batch_size=8, extra=()):
    started = perf_counter()
    destination.mkdir(parents=True, exist_ok=False)
    groups = {scope: set() for scope in CATALOG}
    entries = compile_batches(_batches(groups, batch_size, extra), destination, cache)
    groups = {scope: sorted(keys) for scope, keys in groups.items()}
    record = {"runtime": identity(), "forms": entries, "groups": groups,
              "bindings_sha256": binding_digest(entries, groups)}
    index_bindings(record, scopes=(*CATALOG, EXTRA) if EXTRA in groups else CATALOG)
    (destination / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(json.dumps({"scopes": len(groups), "references": sum(map(len, groups.values())),
                      "modules": len({e["module"] for e in entries.values()}),
                      "unique_kernels": len(entries), "seconds": round(perf_counter() - started, 2),
                      "bytes": sum(p.stat().st_size for p in destination.iterdir())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8, choices=(1, 2, 4, 8),
                        help="Maximum exports per module. Use 1 for the original single-export layout.")
    args = parser.parse_args()
    if dolfinx.has_petsc:
        # Development control on a PETSc host. Windows builds use their real runtime.
        from unittest.mock import patch
        with patch.object(dolfinx, "has_petsc", False):
            build(args.destination, args.cache, batch_size=args.batch_size)
    else:
        build(args.destination, args.cache, batch_size=args.batch_size)
