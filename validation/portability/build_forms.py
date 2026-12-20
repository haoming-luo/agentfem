# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Build a target-specific FFCx pack on a compiler host, never in a case."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from dolfinx import fem, mesh
from mpi4py import MPI
import ufl

from agentfem import forms
from agentfem.backends._compiled_forms import identity, signature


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


def build(destination, cache):
    destination.mkdir(parents=True, exist_ok=False)
    entries = {}
    for expr in q1_forms():
        normalized, _ = signature(expr)
        compiled = fem.compile_form(MPI.COMM_SELF, normalized, jit_options={"cache_dir": cache})
        module = compiled.module
        symbol, = [s for s in dir(module.lib) if s.startswith("form_")]
        binary = Path(shutil.copy(module.__file__, destination))
        entries[normalized.signature()] = {
            "module": module.__name__, "symbol": symbol,
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        }
    record = {"runtime": identity(), "forms": entries}
    (destination / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    build(args.destination, args.cache)
