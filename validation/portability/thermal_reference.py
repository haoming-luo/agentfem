# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent check of the 28 active points in CEA ther3, not a Cast3M run."""
from itertools import product

import numpy as np


def basis(kind, r, s, t):
    """Reference values and derivatives, corners in tensor order."""
    if kind == "T":
        return np.array([1-r-s-t, r, s, t]), np.vstack([-np.ones(3), np.eye(3)])
    if kind == "P":
        base, grad = np.array([1-r-s, r, s]), np.array([[-1., -1.], [1., 0.], [0., 1.]])
    else:
        x, y = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
        a, b = np.where(x, r, 1-r), np.where(y, s, 1-s)
        base, grad = a*b, np.column_stack([(2*x-1)*b, (2*y-1)*a])
    dn = np.column_stack([(1-t)*grad, -base])
    if kind == "Y":
        return np.r_[(1-t)*base, t], np.vstack([dn, [0., 0., 1.]])
    return np.r_[(1-t)*base, t*base], np.vstack([dn, np.column_stack([t*grad, base])])

def rule(kind, rule_name="full"):
    g, w = np.polynomial.legendre.leggauss(3)
    line = tuple(zip((g+1)/2, w/2))
    if kind == "T":
        yield (0.25,)*3, 1./6
    elif kind == "P" and rule_name == "centroid":
        yield (1/3, 1/3, .5), .5
    elif kind == "P":
        for r, s in ((1/6, 1/6), (1/6, 2/3), (2/3, 1/6)):
            for z, a in line:
                yield (r, s, z), a/6
    elif kind == "Y" and rule_name == "pyramid5":
        # Diamond-centred coordinates in TPYR5A transformed to a collapsed cube.
        h = .1531754163448146
        a = .25/(1-h)
        for i, j in product((-1., 1.), repeat=2):
            yield (.5+i*a, .5+j*a, h), 1/(15*(1-h)**2)
        h = .6372983346207416
        yield (.5, .5, h), 1/(15*(1-h)**2)
    else:
        for (r,a), (s,b), (t,c) in product(line, repeat=3):
            yield (r,s,t), a*b*c


def volume(x, rule_name="full"):
    groups = {"T": [], "Y": [], "P": [[3,4,2,9,10,8], [3,5,4,9,11,10]],
              "H": [[6,7,8,9,12,13,14,15]]}
    for start, tip in [(0,24),(8,25),(12,26)]:
        a,b,c,d,e,f,g,h = [start+i for i in (0,1,2,3,6,7,8,9)]
        for q in [(a,b,c,d),(e,f,g,h),(a,b,e,f),(c,d,g,h),(a,c,e,g),(b,d,f,h)]:
            groups["Y"].append([*q,tip])
    for triplet in [(15,16,14),(15,16,17),(17,22,16),(17,22,23),(23,20,21),(23,20,22),
                    (15,20,21),(15,20,14),(15,23,17),(15,23,21),(14,22,16),(14,22,20)]:
        groups["T"].append([*triplet,27])
    K, f = np.zeros((28,28)), np.zeros(28)
    for kind, cells in groups.items():
        for ids in cells:
            X = x[ids]
            for p, w in rule(kind, rule_name):
                N, d = basis(kind,*p)
                J = X.T@d
                B = d@np.linalg.inv(J)
                dv = w*abs(np.linalg.det(J))
                K[np.ix_(ids,ids)] += 100.*dv*B@B.T
                f[ids] += 2.*dv*N*(N@(X[:,2]>=4))
    return K, f


def surface(*, surf=False):
    H = np.zeros((28,28))
    triangles = [[23,20,21], [23,20,22]]
    if surf:
        triangles.extend([[18,19,20], [19,20,21]])
    else:
        q = [18,19,20,21]
        H[np.ix_(q,q)] = 1.5*np.kron([[2,1],[1,2]], [[2,1],[1,2]])/36
    for tri in triangles:
        H[np.ix_(tri,tri)] += .75*(1.+np.eye(3))/12
    return H


def solve(K, f, D):
    free, m = slice(6,None), len(D)
    A = np.block([[K[free,free], D[:,free].T],[D[:,free], np.zeros((m,m))]])
    x = np.linalg.solve(A, np.r_[(f-K@np.full(28,10.))[free],np.zeros(m)])
    u = np.r_[np.zeros(6), x[:22]] + 10.
    return u, -float((K@u-f)[:6].sum())



def probe(x, rule_name, *, surf=False):
    """Solve once with shared vertices and once with an affine common trace.

    The constraints rely on parallelogram faces and these node
    orders. This is a diagnostic, not a tie algorithm for arbitrary meshes.
    """
    K, f = volume(x, rule_name)
    H = surface(surf=surf)
    row = H.sum(1)
    # The triangular convection surface adds a fourth mismatched trace.
    faces = [[8,9,10,11], [14,15,16,17], [14,15,20,21]]
    if surf:
        faces.append([18,19,20,21])
    ties = np.zeros((len(faces), len(x)))
    for k, nodes in enumerate(faces):
        ties[k, nodes] = [1, -1, -1, 1]
    for name, A, b, gradient in (
        ("convection", K+15*H, 3000*row, 15.),
        ("flux", K, 20*surface().sum(1), .2),
        ("source", K, f, None),
    ):
        D = ties if name == "convection" else ties[:3]
        u, power = solve(A, b, D[:0])
        tied, reaction = solve(A, b, D)
        report = dict(F4_C=float(u[20]), power_W=power, affine_F4_C=float(tied[20]),
                      affine_power_W=reaction, max_trace_jump_K=float(abs(D@u).max()/4))
        input_power = 15*row@(200-u) if name == "convection" else b.sum()
        np.testing.assert_allclose(power, input_power, rtol=0., atol=1e-9)
        if gradient is not None:
            exact = 10. + gradient*x[:, 2]
            residual = (A @ exact - b)[6:]
            multipliers = np.linalg.lstsq(D[:, 6:].T, residual, rcond=None)[0]
            np.testing.assert_allclose(D[:, 6:].T @ multipliers, residual, atol=1e-9, rtol=0.)
            np.testing.assert_allclose(tied, exact, atol=1e-9, rtol=0.)
            report.update(max_profile_K=float(abs(u-exact).max()),
                          max_residual_W=float(abs(residual).max()),
                          affine_max_profile_K=float(abs(tied-exact).max()))
        yield name, u, report
