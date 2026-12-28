# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent rectangular-facet LE5 audit, not a production shell implementation.

Two factors on one fixed mesh: membrane shear sampling, and how rotation
about each face normal is stabilized. Local axes here are axial, transverse,
normal. See Cast3M bcoq4, coq4ri, rigi3; no reference values enter assembly.
"""
import json
from itertools import product

import numpy as np

E, NU, H = 210e9, .3, .1
G = E / (2 * (1 + NU))
C = E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
GAUSS = .5 + np.array([-1., 1.]) / np.sqrt(12.)


def rows(x, y, a, b):
    """Tensor product at (x,y) in the unit square. Displacements then rotations."""
    sx, sy = np.array([1-x, x]), np.array([1-y, y])
    d = np.array([-1., 1.])
    n = np.kron(np.kron(sy, sx), np.eye(6))
    dx = np.kron(np.kron(sy, d/a), np.eye(6))
    dy = np.kron(np.kron(d/b, sx), np.eye(6))
    membrane = np.stack([dx[0], dy[1], dx[1] + dy[0]])
    bending = np.stack([dx[4], -dy[3], dy[4] - dx[3]])
    drill = n[5] - .5*(dx[1] - dy[0])
    return membrane, bending, drill, dx[2] + n[4], dy[2] - n[3]


def facet(a, b, centre, diagonal):
    k = np.zeros((24, 24))
    for x, y in product(GAUSS, repeat=2):
        m, bend, drill, _, _ = rows(x, y, a, b)
        if centre:
            m[2] = rows(.5, .5, a, b)[0][2]
        shear = np.stack([rows(.5, y, a, b)[3], rows(x, .5, a, b)[4]])
        k += H * m.T @ C @ m + H**3/12 * bend.T @ C @ bend
        k += (5/6) * G * H * shear.T @ shear
        if not diagonal:
            k += E * H**3/(a*a+b*b) * np.outer(drill, drill)
    if diagonal:
        # The transverse axis is first in the swept Cast3M mesh.
        k[5::6, 5::6] = np.eye(4)*k[3, 3]*1.e-7
    return a*b*k/4


def solve(centre, diagonal, *, amplitude=600e3):
    a = 10 / 16
    dofs = np.arange(17*7*6).reshape(17, 7, 6)
    k = np.zeros((dofs.size, dofs.size))
    f = np.zeros(dofs.size)
    f[dofs[-1, [0, 1, 2, 4, 5, 6], 2]] = amplitude * np.array([-1, -2, -1, 1, 2, 1]) / 4
    tip = dofs[-1, 0, 2]
    root = dofs[0, :, :3].ravel()
    flange = np.kron(np.eye(8), np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]]))
    flange_k = flange.T @ facet(a, .5, centre, diagonal) @ flange
    web_k = facet(a, 1., centre, diagonal)
    for i, j in product(range(16), range(6)):
        ids = dofs[i:i+2, j:j+2].transpose(1, 0, 2).ravel()
        k[np.ix_(ids, ids)] += web_k if 2 <= j < 4 else flange_k
    free = np.setdiff1d(dofs, root)
    u = np.zeros_like(f)
    u[free] = np.linalg.solve(k[np.ix_(free, free)], f[free])
    r = (k @ u - f)[root].reshape(-1, 3)
    np.testing.assert_allclose(r.sum(axis=0), 0., atol=1.e-4)
    # The two flange centrelines are 2 m apart. Root forces must close
    # the axial couple, not just sum to zero.
    y = np.array([-1., -1., -1., 0., 1., 1., 1.])
    z = np.array([-1., -.5, 0., 0., 0., .5, 1.])
    np.testing.assert_allclose(y@r[:, 2]-z@r[:, 1], -2*amplitude, rtol=1.e-9)
    np.testing.assert_allclose(u @ k @ u, f @ u, rtol=1.e-9)

    def stress(i, x):
        ids = dofs[i:i+2, :2].transpose(1, 0, 2).ravel()
        m = rows(x, 0., a, .5)[0]
        return (C @ m @ flange @ u[ids])[0] * 1.e-6
    values = [stress(3, 1.), stress(4, 0.)]
    return dict(membrane_shear="centre" if centre else "full",
                drill="diagonal" if diagonal else "spin",
                torque_Nm=2*amplitude, energy_J=float(.5*f@u),
                tip_m=float(u[tip]), adjacent_MPa=values, axial_MPa=float(np.mean(values)))


def audit():
    cases = [solve(c, d) for c, d in product([False, True], repeat=2)]
    for case in cases:
        if abs(case["axial_MPa"] + 108.) > 108.*.05:
            raise ValueError("LE5 stress outside 5%")
    half = solve(False, False, amplitude=300e3)
    for key in ("tip_m", "axial_MPa", "energy_J"):
        factor = .25 if key == "energy_J" else .5
        np.testing.assert_allclose(half[key], factor*cases[0][key], rtol=1.e-9)
    return cases


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
