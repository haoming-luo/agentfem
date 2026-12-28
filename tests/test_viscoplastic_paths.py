# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0

"""Independent controls for restricted homogeneous paths and meridian offsets."""

import numpy as np
import pytest
import ufl
from mpi4py import MPI

from agentfem import constitutive, eigenstrains, mesh, studies
from agentfem.constitutive.viscoplastic_paths import (
    abouaf_hydrostatic, monotone_memory_tension, norton_chaboche_uniaxial,
)
from agentfem.mechanics.axial_patch import axial_patch_modes


def test_increment_end_balance_differs_from_continuous_traction():
    # Linear kinematic hardening with no recovery and linear overstress:
    # eta ep_dot + (E + C) ep = E * rate * t - sigma_y after first yield.
    law = constitutive.chaboche(young=1200., poisson=.2, yield_stress=3.,
                                backstresses=[(50., 0.), (30., 0.)])
    clock = np.array([0., 1.])
    data = dict(times=clock, strain=.01*clock, viscosity=300., exponent=1.)
    steady = norton_chaboche_uniaxial(law, balance="continuous", **data)
    tau = 300./1280.
    expected = (12./1280.)*(.75 - tau*(1.-np.exp(-.75/tau)))
    np.testing.assert_allclose(steady.plastic_strain[-1], expected, rtol=1.e-8)
    np.testing.assert_allclose(steady.backstresses[:, -1], np.array([50., 30.])*expected)
    end = norton_chaboche_uniaxial(law, **data)
    assert abs(end.plastic_strain[-1]-expected) > 1.e-6
    np.testing.assert_allclose(end.transverse_stress, 0., atol=1.e-9)
    np.testing.assert_allclose(end.axial_stress, 1200.*(data["strain"]-end.plastic_strain))
    finer = np.linspace(0., 1., 9)
    fine = norton_chaboche_uniaxial(law, **{**data, "strain":.01*finer, "times":finer})
    assert abs(fine.plastic_strain[-1]-expected) < abs(end.plastic_strain[-1]-expected)
    with pytest.raises(ValueError, match="Lateral"):
        norton_chaboche_uniaxial(law, lateral_modes=[0., 0.], **data)
    with pytest.raises(ValueError, match="balance"):
        norton_chaboche_uniaxial(law, balance="bad", **data)


def test_reversal_and_rejected_trial_are_independent(monkeypatch):
    law = constitutive.chaboche(young=2000., poisson=.3, yield_stress=2.,
                                backstresses=[(80., 40.)], isotropic_saturation=1.,
                                isotropic_rate=3.)
    e = np.array([0., .004, -.004])
    data = dict(strain=e, times=[0., 1., 3.], viscosity=30., exponent=2.)
    original = norton_chaboche_uniaxial(law, **data)
    assert original.axial_stress[-1] < 0 < original.axial_stress[1]
    assert np.all(np.diff(original.accumulated) > 0.)
    # Simulate a solver mutating its trial buffer before rejecting a substep.
    def fail(rhs, interval, state, **kw):
        from types import SimpleNamespace
        state[:] = np.nan
        return SimpleNamespace(success=False, message="rejected trial")
    with monkeypatch.context() as m:
        m.setattr("agentfem.constitutive.viscoplastic_paths.solve_ivp", fail)
        with pytest.raises(RuntimeError, match="rejected trial"):
            norton_chaboche_uniaxial(law, **data)
    np.testing.assert_array_equal(e, [0., .004, -.004])
    replay = norton_chaboche_uniaxial(law, **data)
    np.testing.assert_array_equal(replay.axial_stress, original.axial_stress)


def test_hydrostatic_constant_porosity_factor():
    # For n=1 and f=1, density follows d(1/rho)/dt = -9 A p(t).
    data = dict(times=[0., 1., 3.], initial_density=.7, coefficient=.001,
                exponent=1., porosity_scale=1., porosity_slope=0.,
                porosity_intercept=0., density_threshold=.5, porosity_cap=2.)
    ep, rho = abouaf_hydrostatic(pressure=[0., 2., 2.], **data)
    np.testing.assert_allclose(1./rho, 1./.7-.009*np.array([0., 1., 5.]), atol=1.e-11)
    np.testing.assert_allclose(np.log(rho/.7), -3.*ep)
    with pytest.raises(ValueError, match="tensile"):
        abouaf_hydrostatic(pressure=[0., -1., 0.], **data)
    with pytest.raises(ValueError, match="increasing"):
        abouaf_hydrostatic(pressure=[0., 1., 1.], **{**data, "times":[0., 0., 1.]})


def test_virgin_elastic_tension_and_invalid_ramp():
    data = dict(times=[0., .5, 1.], stress_modes=(2000., -2000.), branches=[(5., 20., 100.)],
                yield_stress=10., viscosity=100., exponent=3., rate_amplification=0.,
                viscous_hardening=0., yield_hardening=0., saturation=12., stationary=2.,
                memory_rate=3., memory_fraction=.4, isotropic_rate=4., static_recovery=.01)
    elastic = monotone_memory_tension(strain_rate=.001, **data)
    np.testing.assert_array_equal(elastic, np.zeros((3, 3)))
    loaded = monotone_memory_tension(strain_rate=.02, **data)
    assert np.all(loaded[:, -1] > 0.)
    with pytest.raises(ValueError, match="tensile"):
        monotone_memory_tension(strain_rate=-.001, **data)


def test_axisymmetric_prescribed_tensor_and_free_patch():
    study = studies.static_solid(dimension=2, assumption="axisymmetric")
    full = eigenstrains.prescribed(ufl.Identity(3))
    assert full.strain(None, dimension=2, study=study).ufl_shape == (3, 3)
    with pytest.raises(ValueError, match="square tensor"):
        eigenstrains.prescribed(ufl.Identity(2)).strain(None, dimension=2, study=study)
    with pytest.raises(ValueError, match="square tensor"):
        full.strain(None, dimension=2, study=studies.static_solid(
            dimension=2, assumption="plane_stress"))
    domain = mesh.rectangle((0., 0.), (2., 3.), (1, 2), cell_type="quadrilateral",
                            comm=MPI.COMM_SELF)
    bottom = mesh.face(domain, axis="y", value=0., tag=1)
    top = mesh.face(domain, axis="y", value=3., tag=2)
    axis = mesh.face(domain, axis="x", value=0., tag=3)
    stress, xyz, modes = axial_patch_modes(
        domain, study=study, material=constitutive.isotropic_elastic(
            young=1300., poisson=.27, density=1.),
        loaded=top, axis=1, length=3., area=4.*np.pi, fixed=[(axis, 0), (bottom, 1)])
    np.testing.assert_allclose(stress, [1300., -1300.])
    np.testing.assert_allclose(modes[:, :, 0], np.outer([-.27, -.23], xyz[:, 0]), atol=1.e-11)
