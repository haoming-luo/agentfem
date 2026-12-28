# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent 3D radial return with zero thickness stress for the reduced Q4."""
import numpy as np
import pytest
from scipy.optimize import brentq

from test_reduced_director_shell import E, RECT, RHO, _require_native_q4  # noqa: F401
from agentfem import constitutive
from agentfem.mechanics.director_shell import DirectorShell

pytestmark = pytest.mark.usefixtures("_require_native_q4")
NU = .25
EP, SY = (0., .002, .01, .014), (2., 2.3, 3.3, 4.1)
Z = np.linspace(-.1, .1, 7)


def _shell(**kw):
    steel = constitutive.Hill48Plasticity(young=E, poisson=NU, ratios=(1.,)*6,
                                         plastic_strain=EP, yield_stress=SY)
    return DirectorShell(coordinates=RECT, cells=[[0, 1, 2, 3]], thickness=.2, density=RHO,
                         material=steel, hourglass=.05, dt=.05, layers=len(Z), **kw)


def _reference(stress, p, ex, ey=0., gamma=0.):
    # Two nested scalar solves: conventional 3D J2 at prescribed thickness
    # strain, then solve sigma_zz=0. No plane-stress predictor or reduction.
    G = E/(2*(1+NU))
    K = E/(3*(1-2*NU))
    I = np.eye(3)

    def radial(ez):
        de = np.array([[ex, gamma/2, 0.], [gamma/2, ey, 0.], [0., 0., ez]])
        trial = stress + 2*G*de + (K-2*G/3)*np.trace(de)*I
        hydro = np.trace(trial)*I/3
        dev = trial - hydro
        q = np.sqrt(1.5*np.sum(dev*dev))

        def residual(dp):
            return q - 3*G*dp - np.interp(p+dp, EP, SY)

        if residual(0.) <= 0.:
            return trial, p
        dp = brentq(residual, 0., q/(3*G), xtol=1.e-16)
        return hydro + dev*(1.-3*G*dp/q), p+dp

    ez = brentq(lambda e: radial(e)[0][2, 2], -.5, .5, xtol=1.e-16)
    return radial(ez)


def _check(layer, stress, p):
    m, d, tau, peeq = layer
    np.testing.assert_allclose([[m+d, tau, 0.], [tau, m-d, 0.], [0., 0., 0.]],
                               stress, atol=5.e-11, rtol=0.)
    assert peeq == pytest.approx(p, abs=5.e-13)


def test_bending_and_twist_cross_multiple_hardening_segments():
    x, y = RECT[:, :2].T
    u = np.zeros((4, 6))
    u[:, 3], u[:, 4] = .2*x, .075*x-.1*y
    u[:, 5] = np.sqrt(1.-u[:, 3]**2-u[:, 4]**2)-1.
    layers = _shell().probe(u)["layers"][0]
    for layer, z in zip(layers, Z, strict=True):
        _check(layer, *_reference(np.zeros((3, 3)), 0., .2*z, -.1*z, .075*z))
    assert layers[-1, 3] > EP[-1]  # Single return beyond the last knot.
    assert layers[len(Z)//2, 3] == 0.


def test_free_bending_replays_unloading_and_reverse_yield():
    # Fixed midsurface. Antisymmetric director velocities excite pure bending.
    fixed = np.ones((4, 6), bool)
    fixed[:, [3, 5]] = False
    v = np.zeros((4, 6))
    v[:, 3] = .09*RECT[:, 0]
    s = _shell(fixed=fixed, initial_velocity=v)
    history = [(np.zeros((3, 3)), 0.) for _ in Z]
    curvature, forward, reverse = 0., False, False
    for _ in range(110):
        s.advance(1)
        state = s.state
        k = (state.u[1, 3]-state.u[0, 3])/2
        previous = history[-1][1]
        for i, z in enumerate(Z):
            history[i] = _reference(*history[i], z*(k-curvature))
            _check(state.layers[0, i], *history[i])
        curvature = k
        stress, p = history[-1]
        if p > previous + 1.e-8:
            forward |= stress[0, 0] > 0.
            reverse |= stress[0, 0] < 0.
    assert forward and reverse and p > EP[2]


def test_plastic_work_integrates_crossed_knots_and_plateau():
    # A free biaxial expansion crosses the whole table in one increment.
    v = np.zeros((4, 6))
    v[:, :2] = RECT[:, :2]
    shell = _shell(initial_velocity=v)
    shell.advance(1)
    strain = 2*.05/2.05
    stress, p = _reference(np.zeros((3, 3)), 0., strain, strain)
    assert p > EP[-1]
    for layer in shell.state.layers[0]:
        _check(layer, stress, p)
    work = sum((b-a)*(left+right)/2 for a, b, left, right in zip(EP, EP[1:], SY, SY[1:]))
    work += (p-EP[-1])*SY[-1]
    assert shell.state.energy["plastic_work"] == pytest.approx(work*.2*2., rel=1.e-12)
