# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check every installed binding against an individual DOLFINx JIT on a compiler host."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import dolfinx
from dolfinx import fem, mesh
import numpy as np
import ufl

from agentfem.backends import _compiled_forms as runtime

if __package__:
    from .build_forms import plan
else:
    from build_forms import plan


def _state(expr, trial):
    """Distinct live inputs expose coefficient permutations and stale cached values."""
    rng = np.random.default_rng(trial)
    for field in ufl.algorithms.extract_coefficients(expr):
        a = field.x.array
        a[:] = rng.uniform(-.02, .02, a.shape)
    for constant in ufl.algorithms.analysis.extract_constants(expr):
        a = constant.value
        a[...] = rng.uniform(.1, 1.2, a.shape)


def _mark_boundary(expr, domain):
    if not any(i.integral_type() == "exterior_facet" for i in expr.integrals()):
        return expr
    d = domain.topology.dim - 1
    domain.topology.create_connectivity(d, d + 1)
    faces = mesh.exterior_facet_indices(domain.topology)
    tags = mesh.meshtags(domain, d, faces, np.ones(faces.size, dtype=np.int32))
    return ufl.Form([i.reconstruct(subdomain_data=tags) if i.integral_type() == "exterior_facet" else i
                     for i in expr.integrals()])


def _evaluate(obj, options, *, installed):
    expr = obj[0] if isinstance(obj, tuple) else obj
    ufl_domain, = ufl.domain.extract_domains(expr)
    fields = ufl.algorithms.extract_coefficients(expr)
    domain = fields[0].function_space.mesh if fields else mesh.Mesh(ufl_domain.ufl_cargo(), ufl_domain)
    if isinstance(obj, tuple):
        sample = runtime.InstalledExpression(*obj) if installed else fem.Expression(*obj, jit_options=options)
        cells = np.arange(domain.topology.index_map(domain.topology.dim).size_local, dtype=np.int32)

        def read():
            return sample.eval(domain, cells).copy()
    else:
        expr = _mark_boundary(expr, domain)
        args = expr.arguments()
        space = args[0].ufl_function_space() if args else fem.functionspace(domain, ("DG", 0))
        form = runtime.bind(expr, space)[0] if installed else fem.form(expr, jit_options=options)

        def read():
            if len(args) == 2:
                return fem.assemble_matrix(form).to_scipy().toarray()
            if args:
                return fem.assemble_vector(form).array.copy()
            return np.asarray(fem.assemble_scalar(form))

    values = []
    for trial in (1, 2):
        _state(expr, trial)
        values.append(read())
    return np.stack(values)


def verify(cache):
    manifest = json.loads((runtime.directory() / "manifest.json").read_bytes())
    groups = {name: set() for name in runtime.SCOPES}
    seen = set()
    count = 0
    zero = []
    peak = 0.
    # Use the serial UFL definitions on both paths, including their live constants.
    with patch.object(dolfinx, "has_petsc", False):
        for scope, key, obj in plan():
            groups[scope].add(key)
            if key in seen:
                continue
            seen.add(key)
            label = f"{scope} {key}"
            with patch.object(dolfinx.jit, "ffcx_jit", side_effect=AssertionError(label)):
                actual = _evaluate(obj, None, installed=True)
            expected = _evaluate(obj, {"cache_dir": cache}, installed=False)
            if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite response for {label}")
            np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-12, err_msg=label)
            count += actual.size
            if not np.any(actual):
                # A dead traction has zero derivative. An unexcited contact
                # law, on the other hand, needs better inputs before signing off.
                if isinstance(obj, tuple) or ufl.algorithms.expand_derivatives(obj).integrals():
                    raise ValueError(f"Both probes inactive for {label}. Check the input states.")
                zero.append(key)
            peak = max(peak, float(np.max(np.abs(actual - expected))))
    if (not seen or seen != manifest["forms"].keys()
            or {name: sorted(keys) for name, keys in groups.items()} != manifest["groups"]):
        raise ValueError("Installed kernel or group inventory differs from the build plan.")
    return dict(kernels=len(seen), symbolic_zeros=zero, scalars=count, max_abs=peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Trusted, separate JIT control cache.")
    print(json.dumps(verify(parser.parse_args().cache)))
