# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Modal Ritz check for a uniform x-aligned 3-D cantilever. SI, consistent mass."""
from itertools import product
from pathlib import Path
import json

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander, legder, legval
from scipy.linalg import eigvalsh, solve_triangular

L, b, h, E, nu, rho = 10., 1., 2., 2.1e11, 0.30, 7800.
mu, lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
# Odd/even eigencharacters under the two vector reflections, not tip guesses.
families = {"Y": (1, 0), "Z": (0, 1), "T": (1, 1), "X": (0, 0)}


def basis(n, length, kind, fixed=False):
    """Gauss-weighted traces and gradients. First k columns span the low space."""
    if kind == "cells":  # P1 hats then one P2 bubble per cell
        x, w = leggauss(3)
        dx = length/n
        w = np.tile(w * dx/2, n)
        f, g = np.zeros((2, 3*n, 2*n+1))
        for i in range(n):
            rows = slice(3*i, 3*i+3)
            f[rows, i:i+2] = np.column_stack((1-x, 1+x))/2
            g[rows, i:i+2] = np.array([-1, 1])/dx
            f[rows, n+1+i], g[rows, n+1+i] = 1-x*x, -4*x/dx
        f, g, k = f[:, int(fixed):], g[:, int(fixed):], n+1-int(fixed)
    else:  # P0..Pn; P_i+P_{i+1} enforces u(-1)=0
        x, w = leggauss(n+1)
        w *= length/2
        c = np.eye(n+1)
        if fixed:
            c = c[:, :-1] + c[:, 1:]
        f, g = legvander(x, n) @ c, legval(x, legder(c)).T*2/length
        k = f.shape[1]
    f, g = np.sqrt(w[:, None])*f, np.sqrt(w[:, None])*g
    # Preserve the nested spaces by unpivoted QR; resulting mass = rho I.
    q, r = np.linalg.qr(f)
    return (q, solve_triangular(r.T, g.T, lower=True).T), k


def solve(nx, nyz, *, cells=False, release=False):
    """nyz='S2': transverse serendipity. cells=True also restricts x by superdegree."""
    s2 = nyz == "S2"
    n = 2 if s2 else nyz
    assert not cells or s2
    y, z = (basis(n, width, "poly")[0] for width in (b, h))
    x = [basis(nx, L, "cells" if cells else "poly", fixed=not(release and i == 0))
         for i in range(3)]

    def block(i, j, transverse, cols):
        def dd(r, s):
            """Integrals of (d_r v_i)(d_s u_j)."""
            X = x[i][0][int(r==0)].T @ x[j][0][int(s==0)]
            Y = y[int(r==1)][:, transverse[i][0]].T @ y[int(s==1)][:, transverse[j][0]]
            Z = z[int(r==2)][:, transverse[i][1]].T @ z[int(s==2)][:, transverse[j][1]]
            return np.kron(X, Y*Z)[np.ix_(cols[i], cols[j])]
        A = lam*dd(i, j) + mu*dd(j, i)
        if i == j:
            A += mu*sum(dd(a,a) for a in range(3))
        return A

    out = []
    for key, (py, pz) in families.items():
        if release and key != "T":
            continue  # relaxed Ux(0) in doubly-odd torsional sector only
        transverse, cols = [], []
        for i in range(3):
            pq = [(p,q) for p,q in product(range(n+1), repeat=2)
                  if p%2 == py^(i==1) and q%2 == pz^(i==2) and (not s2 or p+q <= 3)]
            transverse.append(np.array(pq).T)
            # CU20: sum only exponents >= 2. The resulting sum must be <= 2.
            cols.append([a*len(pq)+j for a in range(x[i][0][0].shape[1])
                         for j, (p,q) in enumerate(pq) if a < x[i][1] or max(p,q)<2])

        K = np.block([[block(i, j, transverse, cols) for j in range(3)] for i in range(3)])
        np.testing.assert_allclose(K, K.T, rtol=0, atol=1.e-14*np.max(np.abs(K)))
        roots = eigvalsh(K/rho, subset_by_index=(0, 3))
        out.extend((float(np.sqrt(v)/(2*np.pi)), key+str(j+1)) for j,v in enumerate(roots))
    return {key: v for v,key in sorted(out)[:9]}


def check(paths, enrich):
    reference = solve(10, "S2", cells=True)
    for path in paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        np.testing.assert_allclose(report["spectrum_hz"], list(reference.values()),
                                   rtol=1.e-9, atol=0.)
    controls = {"same_solid": reference}
    if enrich:
        # Nested polynomial trial spaces provide upper estimates, not
        # exact 3D frequencies. A free root warp changes the physical BC.
        previous = None
        for nx, nq in [(14, 6), (20, 8), (24, 10)]:
            poles = solve(nx, nq)
            if list(poles) != list(reference) or (
                previous and any(poles[k] > previous[k] for k in poles)
            ):
                raise AssertionError("Check mode ordering / polynomial enrichment")
            controls[f"P{nx} x Q{nq}"] = previous = poles
        controls["released_warp_T1"] = solve(24, 10, release=True)["T1"]
    return controls


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", help="Installed verify_brick_modes.py JSON reports")
    parser.add_argument("--enrich", action="store_true", help="Also solve larger Ritz controls")
    options = parser.parse_args()
    print(json.dumps(check(options.reports, options.enrich), indent=2, allow_nan=False))
