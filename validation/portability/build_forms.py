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
from agentfem.backends._compiled_forms import SCOPES, identity, signature
from agentfem.operators.elasticity import stiffness_operator
from agentfem.results.projection import _projection_forms, _small_strain_expressions


def q1_forms():
    domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=mesh.CellType.quadrilateral)
    space = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    k, h, ambient = (fem.Constant(domain, 1.) for _ in range(3))
    yield forms.diffusion_form(k, u, v) + forms.robin_form(h, u, v, ufl.ds(1))
    # UFL orders constants by creation, not role. Retain the other exact
    # signature when the boundary was created before the material operator.
    yield forms.diffusion_form(ambient, u, v) + forms.robin_form(h, u, v, ufl.ds(1))
    yield forms.scalar_flux_form(h * ambient, v, ufl.ds(1))


def plane_forms():
    for cell in (mesh.CellType.triangle, mesh.CellType.quadrilateral):
        domain = mesh.create_unit_square(MPI.COMM_SELF, 1, 1, cell_type=cell)
        space = fem.functionspace(domain, ("Lagrange", 1, (2,)))
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        load = fem.Constant(domain, np.ones(2))
        yield forms.boundary_load_form(load, v, ufl.ds(1))
        yield forms.body_load_form(load, v)
        material = elasticity.isotropic_elastic(young=1., poisson=.25, density=1.)
        for assumption in ("plane_strain", "plane_stress"):
            study = studies.static_solid(dimension=2, assumption=assumption)
            yield stiffness_operator(u, v, material, study=study).expression
            fields = _small_strain_expressions(fem.Function(space), material, study=study)
            for name, expression in fields.items():
                lhs, rhs, _ = _projection_forms(
                    [(expression, ufl.dx(domain=domain))], domain=domain,
                    family="DG", degree=0, name=name,
                )
                yield lhs
                yield rhs


def build(destination, cache):
    destination.mkdir(parents=True, exist_ok=False)
    entries = {}
    groups = {}
    for scope, generate in zip(SCOPES, (q1_forms, plane_forms), strict=True):
        keys = set()
        for expr in generate():
            normalized, _ = signature(expr)
            key = normalized.signature()
            keys.add(key)
            if key in entries:
                continue
            compiled = fem.compile_form(MPI.COMM_SELF, normalized, jit_options={"cache_dir": cache})
            module = compiled.module
            symbol, = [s for s in dir(module.lib) if s.startswith("form_")]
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
