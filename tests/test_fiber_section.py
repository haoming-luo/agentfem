# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Check axial control and state isolation independently of structural cases."""

import numpy as np
import pytest

from agentfem.constitutive import J2LinearIsotropicHardening
from agentfem.constitutive.concrete_envelope import ConcreteEnvelope
from agentfem.mechanics.fiber_section import FiberSection, rectangle_fibers


def test_asymmetric_grid_and_independent_force_and_curvature():
    y, z, w = rectangle_fibers([0., .2, 2.], [-1., .5, 1.])
    assert sum(w) == pytest.approx(4.)
    assert w@y == pytest.approx(4.)
    assert w@(z*z) == pytest.approx(4/3)
    steel = J2LinearIsotropicHardening(young=100., poisson=.3, yield_stress=5.)
    s = FiberSection((z, w, steel))
    old = s.initial()
    for k in (.005, -.01):
        response = s.equilibrate(k, 2., old, strain_bounds=(-.02, .02), force_atol=1.e-10)
        assert response.extension == pytest.approx(.005)
        assert response.moment == pytest.approx(100*k*4/3)
    with pytest.raises(ValueError):
        s.equilibrate(.01, 30., old, strain_bounds=(-.2, .2), force_atol=1.e-9)
    assert all(x.equivalent_plastic_strain == 0. for x in old[0])


def test_mixed_fibers_and_unloading_do_not_change_accepted_state():
    concrete = ConcreteEnvelope(fc=20., peak_strain=.002, ft=2., softening=100., tension_factor=3.)
    steel = J2LinearIsotropicHardening(young=200000., poisson=.3, yield_stress=200.)
    section = FiberSection(([-1., 1.], 1., concrete), ([0.], .1, steel))
    old = section.initial()
    trial = section.trial(-.002, 0., old)
    np.testing.assert_allclose(trial.stress, [-20., -20., -200.])
    assert not np.any(old[0])
    assert old[1][0].plastic_strain == 0.
    unload = section.trial(-.001, 0., trial.state)
    assert unload.stress[0] == pytest.approx(-20.+20000.*2./3*.001)
    assert trial.state[0][0, 0] == -.002
    # Cracking strain is 0.0001. At twice that, only half of ft remains.
    np.testing.assert_allclose(section.trial(.0002, 0., old).stress, [1., 1., 40.])


def test_out_of_scope_fibers():
    with pytest.raises(ValueError, match="increasing"):
        rectangle_fibers([0., 1.], [1., 0.])
    with pytest.raises(ValueError, match="areas"):
        FiberSection(([0.], 0., None))
    with pytest.raises(ValueError, match="envelope"):
        ConcreteEnvelope(fc=1., peak_strain=.1, ft=.2, softening=1., tension_factor=1.).initial(1)
