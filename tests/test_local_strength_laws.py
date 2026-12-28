# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent tensor and material point checks away from branch changes."""
from dataclasses import replace

import numpy as np
import pytest

from agentfem import constitutive as c
from test_pressure_damage_materials import point


def test_oblique_softening_tangent_irreversibility_and_limits():
    n = np.array([2., -1., 2.])/3
    D = np.outer(n, n)
    law = c.FixedPlaneTension(young=20000., poisson=.25, strength=10.,
                              normal=n, failure_strain=.002)
    # Elastic uniaxial stress at half strength plus a known half opening.
    elastic = 5/20000*(1.25*D-.25*np.eye(3))
    trial = point(law, elastic+.001*D)
    response = law.update(trial)
    np.testing.assert_allclose(response.cauchy_stress, 5*D, atol=1.e-11)
    np.testing.assert_allclose(response.state_new, [.001])
    assert c.check_small_strain_material_tangent(law, trial, relative_step=1.e-8).accepted
    back = law.update(point(law, .4*elastic+.001*D, state=response.state_new))
    np.testing.assert_allclose(back.cauchy_stress, 2*D, atol=1.e-11)
    np.testing.assert_array_equal(back.state_new, response.state_new)
    for e in (.004*D, np.zeros((3,3))):
        with pytest.raises(ValueError, match="closure"):
            law.update(point(law, e, state=response.state_new))
    np.testing.assert_allclose(response.state_new, [.001])
    with pytest.raises(ValueError, match="unit crack"):
        replace(law, normal=(2., 0., 0.))
    with pytest.raises(ValueError, match="failure_strain"):
        replace(law, failure_strain=.0004)


@pytest.mark.parametrize("slope", [0., 1.2])
def test_voce_yield_surface_and_pressure_tangent(slope):
    law = c.PressureScaledVoceJ2(young=2000., poisson=.25, initial_ratio=.01,
                                 saturation_ratio=.02, hardening_ratio=.5,
                                 pressure_slope=slope)
    e = np.array([[.01,.018,0.],[.018,.002,.003],[0.,.003,0.]])
    trial = point(law, e)
    response = law.update(trial)
    s = response.cauchy_stress
    p = response.state_new[6]
    assert p > 0
    tr = np.trace(e)
    scale = 1 + (5/3)*slope*tr*np.cbrt(1+tr)
    assert np.trace(s) == pytest.approx(4000*tr/scale)
    q = np.sqrt(1.5)*np.linalg.norm(s-np.trace(s)/3*np.eye(3))
    assert q == pytest.approx(800*(.02-.01*np.exp(-50*p))/scale)
    assert c.check_small_strain_material_tangent(law, trial, relative_step=1.e-8).accepted
    with pytest.raises(ValueError):
        law.update(point(law,-np.eye(3)))
    with pytest.raises(ValueError):
        replace(law, saturation_ratio=.009)
