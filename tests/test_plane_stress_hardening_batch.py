# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent oracle: 3D return mapping with a local zero-thickness-stress solve."""
import numpy as np
import pytest

from agentfem.constitutive import J2LinearIsotropicHardening, J2PlasticState
from agentfem.constitutive.plasticity import _plane_stress_update


@pytest.mark.parametrize("H", [0., 1300., 55000., 300000.])
@pytest.mark.parametrize("nu", [-.2, .29, .46])
def test_batch_cyclic_equivalence_and_consistent_tangent(H, nu):
    metal = J2LinearIsotropicHardening(210000., nu, 245., H)
    pe = np.zeros((2, 3))
    p = np.zeros(2)
    states = [J2PlasticState(), J2PlasticState()]
    i, j = np.array([0, 1, 0]), np.array([0, 1, 1])
    for e in (np.array([[.004, 0., .003], [.0001, 0., .0001]]),
              np.array([[.0039, 0., .003], [0., -.003, .004]]),
              np.array([[-.004, .001, -.001], [.003, .002, 0.]])):
        old = pe.copy(), p.copy()
        sig, D, new_pe, new_p = metal.plane_stress_batch(e, pe, p)
        np.testing.assert_array_equal(pe, old[0])
        np.testing.assert_array_equal(p, old[1])
        assert np.all(new_p >= p)
        for n, (x, y, g) in enumerate(e):
            ref = _plane_stress_update(metal, np.array([[x, g/2, 0.], [g/2, y, 0.], [0., 0., 0.]]), states[n])
            states[n] = ref.state
            np.testing.assert_allclose(sig[n], ref.stress[i, j], atol=1e-7)
            np.testing.assert_allclose(new_pe[n], ref.state.plastic_strain[i, j]*[1., 1., 2.], atol=2e-11)
            assert new_p[n] == pytest.approx(ref.state.equivalent_plastic_strain, abs=2e-11)
            np.testing.assert_allclose(D[n], ref.algorithmic_tangent[i[:, None], j[:, None], i, j],
                                       rtol=1e-7, atol=1e-4)
        for k, delta in enumerate(np.eye(3)*1e-8):
            plus, minus = (metal.plane_stress_batch(e+de, pe, p)[0] for de in (delta, -delta))
            np.testing.assert_allclose(D[:, :, k], (plus-minus)/2e-8, rtol=1e-6, atol=.001)
        pe, p = new_pe, new_p


def test_uniaxial_hardening_and_state_guard():
    E, Y, H = 200000., 250., 2000.
    metal = J2LinearIsotropicHardening(E, .3, Y, H)
    p = .003
    s = Y + H*p
    strain = np.array([s/E + p, -.3*s/E - .5*p, 0.])
    sig, _, _, eq = metal.plane_stress_batch(strain, np.zeros(3), 0.)
    np.testing.assert_allclose(sig, [s, 0., 0.], atol=1e-9)
    assert eq == pytest.approx(p)
    for bad in (np.nan, -.01, [.003]):
        with pytest.raises(ValueError, match="accumulated"):
            metal.plane_stress_batch(strain, np.zeros(3), bad)
