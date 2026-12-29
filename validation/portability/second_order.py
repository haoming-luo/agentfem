# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent MMS for a heterogeneous damped scalar wave on [0,1]^2."""
import json
from math import cos, log2, sin, pi, sqrt

import numpy as np
import ufl
from dolfinx import fem
from agentfem import fields, mesh, operators, problems, results, time, verification as vf

T = 0.5
L2_TOL = 0.005


def amplitudes(t):
    g = cos(2*t) + 0.3*sin(2*t)
    return g, -2*sin(2*t) + 0.6*cos(2*t), -4*g


def profile(x):
    return 1. + 0.2*np.cos(pi*x[0])*np.cos(pi*x[1])


def build(n, damping=0.35):
    """Return the fixed system, unknown and endpoint callback without solving."""
    domain = mesh.rectangle((0., 0.), (1., 1.), (n, n))
    w = fields.scalar_unknown(domain, name="wave", degree=1)
    w.value.interpolate(profile)
    p, q = w.trial, w.test
    x, y = ufl.SpatialCoordinate(domain)
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 8})
    b = 1 + 0.2*ufl.cos(pi*x)*ufl.cos(pi*y)
    g, gt = fem.Constant(domain, 0.), fem.Constant(domain, 0.)
    c = fem.Constant(domain, float(damping))

    def update(t):
        g.value, gt.value, _ = amplitudes(t)

    # -div((1+x) grad b) = -(1+x) Laplacian b - b_x.
    # No surface load: the normal derivative vanishes on all four edges.
    diffusion = 2*pi**2*(1+x)*(b-1) + 0.2*pi*ufl.sin(pi*x)*ufl.cos(pi*y)
    # Manufactured forcing uses fixed physical data, even in the negative test.
    f = ((-4*(1+x**2)+2)*b + diffusion)*g + 0.35*b*gt
    wrap = operators.from_ufl
    M = wrap((1+x**2)*p*q*dx, name="inertia")
    C = wrap(c*p*q*dx, name="damping")
    K = wrap(((1+x)*ufl.inner(ufl.grad(p), ufl.grad(q)) + 2*p*q)*dx, name="restoring")
    F = wrap(f*q*dx, name="manufactured")
    return operators.second_order_system(M, K, C=C, F=F), w, update, b, dx


def reference_amplitude(w):
    return fem.Constant(w.value.function_space.mesh, 0.)


def terms(n=2):
    """Public inventory for precompiled targets. Never solve or compile here."""
    from agentfem.backends import precompiled as pc
    system, w, _, b, dx = build(n)
    # The three diagnostic fields share a scalar space and a live amplitude.
    norm = w.value - reference_amplitude(w)*b
    return tuple(pc.problem_integrals(system, measure=dx, norms=(norm,)))


def errors(state, t, b, dx, scale):
    # Exact ||b||_2^2 = 1 + (0.2)^2/4. Do not interpolate the exact solution.
    values = {}
    for name, alpha in zip("uva", amplitudes(t)):
        scale.value = alpha
        err = getattr(state, name).value - scale*b
        values[name] = results.l2_norm(err, measure=dx) / (abs(alpha)*sqrt(1.01))
    return values


def wave_step(n, steps, damping=0.35):
    system, w, update, b, dx = build(n, damping)
    forcing = time.input_update(update, effects="rhs", identity={
        "model": "heterogeneous-wave-v1", "damping": damping, "forcing_damping": 0.35})
    step = problems.second_order_transient_run(
        system, current=w, initial_velocity=lambda x: 0.6*profile(x),
        dt=T/steps, steps=steps, update_load=forcing, save_every=1, progress=False)
    return step, b, dx, reference_amplitude(w)


def run(n, steps, damping=0.35, *, output=None):
    step, b, dx, scale = wave_step(n, steps, damping)
    initial = errors(step.state, 0., b, dx, scale)
    result = step.solve_result(output=output)
    if output is None:
        result.add_field("wave_t", step.state.v.value)
        result.add_field("wave_tt", step.state.a.value)
    final = errors(step.state, T, b, dx, scale)
    return result, initial, final


def field_claims(initial, final, *, first="initial"):
    return [vf.VerificationClaim.compare(
        name=f"{point}_{key}", observable=f"relative L2 error of {key} at {point}",
        actual=value, expected=0., absolute_tolerance=L2_TOL,
        reference="B(x,y) * d^j/dt^j [cos(2t)+0.3 sin(2t)], j=0,1,2")
        for point, sample in ((first, initial), ("final", final))
        for key, value in sample.items()]


def refine(axis, grids, *, output=None):
    rows = []
    claims = []
    for n, steps in grids:
        result, initial, final = run(n, steps, output=output if (n, steps) == grids[-1] else None)
        runtime = result.verify("engineering")
        runtime.require()
        row = dict(n=n, steps=steps, dt=T/steps, initial=initial, final=final)
        if rows:
            orders = {key: log2(rows[-1]["final"][key]/final[key]) for key in "uva"}
            row["order"] = orders
            for key, order in orders.items():
                claims.append(vf.VerificationClaim.compare(
                    name=f"{axis}_{len(rows)}_{key}", observable=f"{axis} order of {key}",
                    actual=order, expected=2., absolute_tolerance=0.25,
                    reference="Q1 smooth solution / average-acceleration Newmark",
                    evidence={"previous": rows[-1]["final"][key], "current": final[key]}))
        rows.append(row)
    report = result.verify("release", claims=claims + field_claims(initial, final))
    report.require("verified")
    return result, dict(samples=rows, trust=report.trust_level)


def wrong_damping():
    result, initial, final = run(16, 100, damping=0.70)
    claims = field_claims(initial, final)
    report = result.verify("release", claims=claims)
    failures = {c.name for c in report.claims if c.status == "failed"}
    if (result.status != "completed" or not report.converged or report.acceptable
            or failures != {"initial_a", "final_v", "final_a"}):
        raise AssertionError(report.as_dict())
    return result, dict(initial=initial, final=final, converged=report.converged,
                        accepted=report.acceptable, failed=sorted(failures))


def verify(*, output=None):
    checks = {
        "mesh": refine("mesh", [(4, 100), (8, 100), (16, 100)], output=output),
        "time": refine("time", [(64, 2), (64, 4), (64, 8)]),
        "wrong_damping": wrong_damping(),
    }
    return {key: data for key, (_, data) in checks.items()}


def project_run(args):
    """Exercise an installed project in independent pause and resume processes."""
    from agentfem import project

    context = project.current_run()
    step, b, dx, scale = wave_step(32, 100, damping=args.damping)
    if args.pause:
        project.execute_step(step, context=context, policy=project.RunPolicy(until_step=37))
        return
    if args.resume:
        step.load_checkpoint(args.resume)
    start = errors(step.state, step.completed_steps * step.dt, b, dx, scale)
    result = step.solve_result(output=context.artifact("wave.xdmf"))
    end = errors(step.state, T, b, dx, scale)
    claims = field_claims(start, end, first="restored" if args.resume else "initial")
    result.verify("release", claims=claims).require("verified")
    context.publish(result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--continuous", action="store_true")
    action.add_argument("--pause", action="store_true")
    action.add_argument("--resume")
    parser.add_argument("--damping", type=float, default=.35)
    args = parser.parse_args()
    if args.continuous or args.pause or args.resume:
        project_run(args)
    else:
        print(json.dumps(verify(), indent=2, allow_nan=False))
