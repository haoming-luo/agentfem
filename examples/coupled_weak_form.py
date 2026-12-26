# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Coupled reaction–diffusion with a known time history (dimensionless, JIT)."""

from math import log2, sqrt

import ufl
from dolfinx import fem

from agentfem import fields, mesh, problems, results
from agentfem.verification import VerificationClaim


def solve(domain, rate, steps):
    # Initially zero, insulated edges. A_t - ΔA = s and B_t - ΔB = 2s.
    w = fields.mixed_scalar_unknown(domain, degrees={"A": 1, "B": 1})
    old = w.value.copy()
    a, b = ufl.split(w.value)
    a0, b0 = ufl.split(old)
    p, q = ufl.split(w.test)
    dt = 1.0 / steps
    source = fem.Constant(domain, float(rate)) * (1 + a - b)**3
    storage = ((a-a0)*p + (b-b0)*q) / fem.Constant(domain, dt)
    diffusion = ufl.inner(ufl.grad(a), ufl.grad(p)) + ufl.inner(ufl.grad(b), ufl.grad(q))
    residual = (storage + diffusion - source*(p + 2*q)) * ufl.dx
    step = problems.nonlinear_first_order_transient_run(
        residual=residual, current=w, previous=old, dt=dt, steps=steps, progress=False)
    result = step.solve_result()

    # Uniform solution: B = 2A, A' = rate*(1-A)^3. Compare at t=1.
    exact = 1 - 1/sqrt(1 + 2*rate)
    errors = {}
    claims = []
    for name, target, limit in (("A", exact, 0.003), ("B", 2*exact, 0.006)):
        error = results.l2_norm(result.field(name) - target, measure=ufl.dx(domain=domain))
        errors[name] = error
        claims.append(VerificationClaim.compare(
            name=name, observable="L2_error", actual=error, expected=0.,
            absolute_tolerance=limit, reference=f"{name}(1) = {target}"))
    if steps == 80:
        result.verify("release", claims=claims).require()
    else:
        result.verify().require()
    return errors


def main():
    domain = mesh.rectangle((0., 0.), (1., 1.), (4, 4), cell_type="triangle")
    for rate in (0.5, 1.0):
        rows = [solve(domain, rate, n) for n in (20, 40, 80)]
        for name in ("A", "B"):
            errors = [row[name] for row in rows]
            orders = [log2(a/b) for a, b in zip(errors, errors[1:])]
            if min(orders) <= 0.94:
                raise RuntimeError(f"Unexpected time orders for {name}: {orders}")
            if domain.comm.rank == 0:
                print(rate, name, errors, orders)


if __name__ == "__main__":
    main()
