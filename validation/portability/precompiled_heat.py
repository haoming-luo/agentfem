# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""DOLFINx 0.11 feasibility probe only. No AgentFEM runtime or product loader."""

import importlib.util
from multiprocessing import get_context
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dolfinx import fem, mesh
from dolfinx.fem.forms import CompiledForm
from mpi4py import MPI
import numpy as np
from scipy.sparse.linalg import spsolve
import ufl


def wall(nx, conductivity):
    domain = mesh.create_rectangle(
        MPI.COMM_SELF, [[0., 0.], [1., 0.2]], [nx, 6],
        cell_type=mesh.CellType.quadrilateral,
    )
    space = fem.functionspace(domain, ("Lagrange", 1))
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    k, h, air = [fem.Constant(domain, float(x)) for x in (conductivity, 25, 300)]
    a = k * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + h * u * v * ufl.ds(2)
    return domain, space, (a, h * air * v * ufl.ds(2))


def build(folder, cache):
    for i, expr in enumerate(wall(30, 45)[2]):
        c = fem.compile_form(MPI.COMM_SELF, expr, jit_options={"cache_dir": cache})
        # One form per module. Keep no generated source, compiled addresses or mesh.
        target = folder / str(i)
        target.mkdir()
        shutil.copy(c.module.__file__, target)


def bind(directory, expr, spaces, domain, facets):
    # Only load this probe's own temporary binaries on this host and interpreter.
    binary, = directory.iterdir()
    spec = importlib.util.spec_from_file_location(binary.name.split(".")[0], binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name, = [n for n in dir(module.lib) if n.startswith("form_")]
    form = CompiledForm(expr, getattr(module.lib, name), module, "", np.float64)
    constants = {c: c for c in expr.constants()}
    sides = {fem.IntegralType.exterior_facet: [(2, facets)]}
    return fem.create_form(form, spaces, domain, sides, {}, constants)


def check(folder, nx, k):
    domain, space, (a, load) = wall(nx, k)
    domain.topology.create_connectivity(1, 2)
    domain.topology.create_connectivity(2, 1)
    edges = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 1))
    facets = fem.compute_integration_domains(fem.IntegralType.exterior_facet, domain.topology, edges)
    matrix = bind(folder / "0", a, [space, space], domain, facets)
    rhs = bind(folder / "1", load, [space], domain, facets)
    A = fem.assemble_matrix(matrix).to_scipy().tocsr(copy=True)
    b = fem.assemble_vector(rhs).array.copy()
    x = space.tabulate_dof_coordinates()[:, 0]
    hot = np.isclose(x, 0)
    T = np.full_like(x, 400.)
    T[~hot] = spsolve(A[~hot][:, ~hot], b[~hot] - A[~hot][:, hot] @ T[hot])

    # Unit depth. Check every node and the reaction on the prescribed edge.
    flux = 100 / (1 / k + 1 / 25)
    error = np.max(np.abs(T - (400 - x * flux / k)))
    power_error = abs((A @ T - b)[hot].sum() - 0.2 * flux)
    print(f"{nx}x6 k={k} T_min={T.min():.10f} K errors={error:.3g} K, {power_error:.3g} W")
    if not (error < 1e-8 and power_error < 1e-7):
        raise ArithmeticError("Temperature or heat rate disagrees with the analytical wall.")


def consume(folder):
    with patch("dolfinx.jit.ffcx_jit", side_effect=AssertionError("unexpected JIT")):
        check(folder, 30, 45)
        check(folder, 17, 15)


def run_child(target, *args):
    process = get_context("spawn").Process(target=target, args=args)
    process.start()
    process.join(90)
    if process.is_alive():
        process.terminate()
        process.join(5)
        raise TimeoutError(target.__name__)
    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} exited with {process.exitcode}")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        with TemporaryDirectory() as cache:
            run_child(build, Path(folder), Path(cache))
        run_child(consume, Path(folder))
