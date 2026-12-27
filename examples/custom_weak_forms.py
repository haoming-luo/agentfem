# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Two dimensionless manufactured problems on the unit square (JIT runtime)."""

import numpy as np
import ufl

from agentfem import constraints, fields, mesh, operators, problems, results
from agentfem.verification import VerificationClaim


def solve(n, *, nonlinear):
    domain = mesh.rectangle((0, 0), (1, 1), (n, n))
    u = fields.scalar_unknown(domain, name="concentration")
    v = u.test
    wall = constraints.scalar_dirichlet(
        u.space, marker=lambda x: np.any(np.isclose(x[:2], 0) | np.isclose(x[:2], 1), axis=0),
        value=0.0, name="zero_boundary",
    )
    x, y = ufl.SpatialCoordinate(domain)
    a, b = x * (1 - x), y * (1 - y)
    exact = 16 * a * b
    # Hand differentiation; the source never uses the discrete solution.
    lap = -32 * (a + b)
    ux, uy = 16 * (1 - 2*x) * b, 16 * (1 - 2*y) * a
    if nonlinear:
        # -div((1 + u²) grad u) = f
        f = -(1 + exact**2) * lap - 2 * exact * (ux**2 + uy**2)
        w = u.value
        flux = (1 + w**2) * ufl.grad(w)
        residual = operators.from_ufl(
            (ufl.inner(flux, ufl.grad(v)) - f*v) * ufl.dx, name="balance", role="residual")
        problem = problems.nonlinear(residual, w, constraints=[wall])
    else:
        # -div((1 + x) grad u) + (2 + y) u = f
        f = -(1 + x)*lap - ux + (2 + y)*exact
        diffusion = operators.diffusion_operator(u, conductivity=1 + x)
        reaction = operators.from_ufl((2 + y)*u.trial*v*ufl.dx, name="reaction")
        source = operators.from_ufl(f*v*ufl.dx, name="source")
        problem = problems.linear_system(diffusion + reaction, source, unknown=u, constraints=[wall])

    result = problem.solve_result()
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 10})
    error = results.l2_norm(result.field(u.name) - exact, measure=dx)
    result.add_quantity("L2_error", error)
    claim = VerificationClaim.compare(
        name="manufactured", observable="L2_error", actual=error, expected=0.,
        absolute_tolerance=2/n**2, reference="16 x(1-x) y(1-y), Q1 on the unit square")
    result.verify("release", claims=[claim]).require()
    return result


if __name__ == "__main__":
    for nonlinear in (False, True):
        label = "nonlinear" if nonlinear else "linear"
        for n in (8, 16, 32):
            result = solve(n, nonlinear=nonlinear)
            print(label, n, result.quantity("L2_error"))
        results.write_result_fields(result, f"{label}.xdmf")
