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

from agentfem import forms, studies
from agentfem.constitutive import elasticity
from agentfem.backends._compiled_forms import CATALOG, PLANE, identity, signature, expression_key
from agentfem.operators.elasticity import stiffness_operator
from agentfem.results.projection import _projection_forms, _small_strain_expressions


def heat_forms(domain, *, transient):
    space = fem.functionspace(domain, ("Lagrange", 1))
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
    material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
    for assumption in (("plane_strain", "plane_stress") if dim == 2 else (None,)):
        study = studies.static_solid(dimension=dim, assumption=assumption)
        yield stiffness_operator(u, v, material, study=study).expression
        fields = _small_strain_expressions(fem.Function(space), material, study=study)
        for name, expression in fields.items():
            lhs, rhs, _ = _projection_forms(
                [(expression, ufl.dx(domain=domain))], domain=domain,
                family="DG", degree=0, name=name,
            )
            yield lhs
            yield rhs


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
    for cell in cells:
        factory = mesh.create_unit_square if cell in PLANE else mesh.create_unit_cube
        shape = (1, 1) if cell in PLANE else (1, 1, 1)
        domain = factory(MPI.COMM_SELF, *shape, cell_type=mesh.CellType[cell])
        if physics == "elasticity":
            yield from elastic_forms(domain, degree)
        elif physics == "small_strain_j2":
            yield from material_forms(domain, degree)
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
