# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Recover measured width/thickness ratios from independent uniaxial directions."""
import numpy as np
import pytest

from agentfem.constitutive import Hill48Plasticity


@pytest.mark.parametrize("data", [(1.,1.,1.), (1.79,1.51,2.27), (.6,.83,1.4)])
def test_lankford_associated_flow(data):
    ratios = Hill48Plasticity.ratios_from_lankford(
        r0=data[0], r45=data[1], r90=data[2], shear13=.92, shear23=1.07)
    assert ratios[4:] == (.92, 1.07)
    law = Hill48Plasticity(young=206000., poisson=.3, ratios=ratios,
                           plastic_strain=(0., 1.), yield_stress=(100., 200.)).law
    for angle, r in zip(np.deg2rad([0.,45.,90.]), data):
        direction = np.array([np.cos(angle), np.sin(angle), 0.])
        width = np.cross([0.,0.,1.], direction)
        q, flow = law.response(np.outer(direction, direction))
        if angle == 0.:
            assert q == pytest.approx(1.)
        assert np.trace(flow) == pytest.approx(0., abs=1.e-13)
        assert (width @ flow @ width)/flow[2,2] == pytest.approx(r, abs=1.e-12)


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf])
def test_lankford_rejects_unphysical_ratios(bad):
    with pytest.raises(ValueError, match="Lankford"):
        Hill48Plasticity.ratios_from_lankford(r0=1.,r45=bad,r90=1.)


def test_large_shear_return_never_accepts_an_unconverged_point():
    from agentfem._trial_failures import MaterialReturnError
    from agentfem.constitutive._hill48 import Hill48, hill_point_trial

    target = np.array([[1.125, 0., 0.], [.25, .75, 0.], [0., 0., 1.]])
    law = Hill48((1.,) * 6)
    def integrate(count):
        fp, p = np.eye(3), 0.
        for j in range(1, count + 1):
            F = np.eye(3) + (target - np.eye(3)) * (j / count)
            P, fp, p, A = hill_point_trial(
                F, fp, p, law=law, young=1.e5, poisson=.3,
                strength=lambda x: np.interp(x, [0., .1, .2], [100., 200., 250.]),
                tangent=True, _batch_jacobian=True)
            assert np.isfinite(P).all() and np.isfinite(A).all()
            assert np.linalg.det(fp) == pytest.approx(1., abs=1.e-10)
        assert p > 0.

    # A solver may later converge directly; never require a particular failure.
    try:
        integrate(1)
    except MaterialReturnError as exc:
        assert exc.replay["residual_inf"] > 1.e-10
        np.testing.assert_array_equal(exc.replay["F"], target)
        np.testing.assert_array_equal(exc.replay["Fp_old"], np.eye(3))
    integrate(8)
