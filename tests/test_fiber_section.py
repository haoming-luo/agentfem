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


def test_in_place_law_restarts_each_probe_from_committed_history():
    class InPlaceLaw:
        def initial(self, count):
            return {"visits": np.zeros(count)}

        def trial(self, strain, state):
            state["visits"] += 1
            return strain * state["visits"], state

    section = FiberSection(([-1., 1.], 1., InPlaceLaw()))
    old = section.initial()
    with pytest.raises(ValueError):
        section.equilibrate(.1, 1., old, strain_bounds=(-.2, .2), force_atol=1.e-10)
    np.testing.assert_array_equal(old[0]["visits"], [0., 0.])

    # N = 2 * extension, M = 2 * curvature, regardless of the root search.
    trial = section.equilibrate(.1, 1., old, strain_bounds=(-1., 1.), force_atol=1.e-10)
    assert trial.extension == pytest.approx(.5)
    assert trial.moment == pytest.approx(.2)
    np.testing.assert_array_equal(trial.state[0]["visits"], [1., 1.])
    retry = section.trial(.5, .1, old)
    np.testing.assert_allclose(retry.stress, trial.stress, atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(old[0]["visits"], [0., 0.])


def test_reused_material_buffer_does_not_change_a_previous_response():
    class BufferedLaw:
        def initial(self, count):
            self.buffer = np.zeros(count)
            return self.buffer

        def trial(self, strain, state):
            self.buffer[:] = strain + state
            return strain, self.buffer

    section = FiberSection(([-1., 1.], 1., BufferedLaw()))
    old = section.initial()
    trial = section.trial(.5, .25, old)
    section.trial(.25, 0., trial.state)
    np.testing.assert_array_equal(old[0], [0., 0.])
    np.testing.assert_array_equal(trial.state[0], [.25, .75])


@pytest.mark.parametrize("bad", [np.array([.1, .2]), np.array([.1]), np.nan, np.inf, 1j])
def test_one_finite_real_strain_plane_per_section(bad):
    steel = J2LinearIsotropicHardening(young=100., poisson=.3, yield_stress=5.)
    section = FiberSection(([-1., 1.], 1., steel))
    old = section.initial()
    with pytest.raises(ValueError, match="extension"):
        section.trial(bad, 0., old)
    with pytest.raises(ValueError, match="curvature"):
        section.equilibrate(bad, 0., old, strain_bounds=(-.1, .1), force_atol=1.e-9)


@pytest.mark.parametrize("invalid", [
    {"axial": [0.]}, {"strain_bounds": ([-.1], [.1])}, {"force_atol": [1.e-9]},
])
def test_equilibrium_controls_are_scalars(invalid):
    steel = J2LinearIsotropicHardening(young=100., poisson=.3, yield_stress=5.)
    section = FiberSection(([-1., 1.], 1., steel))
    controls = dict(axial=0., strain_bounds=(-.1, .1), force_atol=1.e-9)
    with pytest.raises(ValueError, match="scalar"):
        section.equilibrate(0., state=section.initial(), **(controls | invalid))


def test_out_of_scope_fibers():
    with pytest.raises(ValueError, match="increasing"):
        rectangle_fibers([0., 1.], [1., 0.])
    with pytest.raises(ValueError, match="areas"):
        FiberSection(([0.], 0., None))
    with pytest.raises(ValueError, match="envelope"):
        ConcreteEnvelope(fc=1., peak_strain=.1, ft=.2, softening=1., tension_factor=1.).initial(1)
