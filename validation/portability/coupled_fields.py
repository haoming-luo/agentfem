# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Three coupled Neumann fields: manufactured solution and wrong-k check."""
from math import pi
import json
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem
from agentfem import fields, mesh, problems, results, verification

NAMES = ("u", "v", "w")


def model(n, k, source_k):
    domain = mesh.rectangle((0., 0.), (1., 1.), (n, n), cell_type="triangle")
    state = fields.mixed_scalar_unknown(domain, degrees=dict.fromkeys(NAMES, 1))
    old = state.value.copy()  # both start at zero
    U, V, W = current = ufl.split(state.value)
    t = fem.Constant(domain, 0.)
    dt = .25

    def update(now):
        t.value = now

    x, y = ufl.SpatialCoordinate(domain)
    X, Y = ufl.cos(pi*x), ufl.cos(pi*y)
    A, B, C = exact = (1 + .2*X, 1 + .3*Y, 1 - .1*X*Y)
    # Exact fields t*(A,B,C); Laplacian eigenvalues of deviations: -π²,-π²,-2π².
    r, s = source_k*t**3*(A-B)**3, t**3*(B-C)**3
    sources = (A + .2*pi**2*t*X + r, B + .15*pi**2*t*Y - r + s,
               C - .05*pi**2*t*X*Y - s)
    R, S = k*(U-V)**3, (V-W)**3
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 8})
    # No boundary load: homogeneous natural flux on all four sides.
    residual = sum(
        ((a-b)/dt + reaction - f)*p + D*ufl.dot(ufl.grad(a), ufl.grad(p))
        for a, b, p, D, reaction, f in zip(current, ufl.split(old), ufl.split(state.test),
                                           (1., .5, .25), (R, -R+S, -S), sources)
    ) * dx
    step = problems.nonlinear_first_order_transient_run(
        residual=residual, current=state, previous=old, dt=dt, steps=4,
        update_load=update, save_every=1, progress=False)
    return step, exact, dx


def solve(n, k, source_k, output=None):
    step, exact, dx = model(n, k, source_k)
    result = step.solve_result(output=output)
    vals = [result.field(name) for name in NAMES]
    err = np.array([results.l2_norm(a-b, measure=dx) for a, b in zip(vals, exact)])
    mass = results.integral(sum(vals), measure=dx)
    print(f"k={k}, source={source_k}, n={n}: L2={err}, mass={mass:.16g}", flush=True)
    assert abs(mass-3.) < 1e-7 and step.completed_steps == 4
    if n == 32:
        claims = [verification.VerificationClaim.compare(
            name=name, observable="final L2 error", actual=e, expected=0.,
            absolute_tolerance=.0008, reference="manufactured solution")
            for name, e in zip(NAMES, err)]
        claims.append(verification.VerificationClaim.compare(
            name="mass", observable="total integral", actual=mass, expected=3.,
            absolute_tolerance=1e-7, reference="integrated balance"))
        report = result.verify("release", claims=claims)
        print("release:", report.trust_level, report.acceptable, [c.status for c in claims])
        assert report.converged and claims[-1].status == "passed"
        if source_k == k:
            report.require()
            assert report.acceptable and np.all(err < .0008)
        else:
            assert not report.acceptable and any(c.status == "failed" for c in claims[:-1])
        result.write_manifest(f"result-k{k}.json", include_histories=True)
    return [*map(float, err), float(mass)]


def read_back(path):
    times = results.inspect_visualization(path)["saved_times"]
    np.testing.assert_array_equal(times, np.linspace(0, 1, 5))
    samples = []
    for i, t in enumerate(times):
        frame = results.read_visualization_frame(path, frame=i)
        X, Y = np.cos(pi*frame.points[:, :2]).T
        ref = t*np.array([1+.2*X, 1+.3*Y, 1-.1*X*Y])
        data = np.array([frame.point_data[key] for key in NAMES])
        np.testing.assert_allclose(data, ref, atol=.002, rtol=0)
        # Tiny coordinate noise can reorder a whole row. Verify the full
        # manufactured grid before matching by lattice index, never field value.
        grid = np.arange(33) / 32
        expected = np.column_stack((np.tile(grid, 33), np.repeat(grid, 33)))
        xy = frame.points[:, :2]
        order = np.lexsort(np.rint(xy * 32).T)
        np.testing.assert_allclose(xy[order], expected, atol=1e-13, rtol=0)
        samples.append(data[:, order])
        print(f"XDMF t={t}, {data.shape}, max nodal error={abs(data-ref).max():.6g}")
    np.save("history.npy", samples)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    path = "fields.xdmf"
    measurements = {}
    for k in (1, 2):
        rows = np.array([solve(n, k, k, path if (n, k) == (32, 1) else None)
                           for n in (8, 16, 32)])
        measurements[str(k)] = rows.tolist()
        errors = rows[:, :3]
        orders = np.log2(errors[:-1]/errors[1:])
        print("orders:", orders)
        assert np.all(orders > 1.8)
    measurements["control"] = solve(32, 0, 1)
    read_back(path)
    Path("measurements.json").write_text(json.dumps(measurements, allow_nan=False))
