# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent controls for the 3D small-strain pressure and damage laws."""
from dataclasses import replace

import numpy as np
import pytest

from agentfem import constitutive as c
from agentfem.materials import TemperaturePropertyTable


def point(law, strain, *, state=None, temperature=None):
    return c.SmallStrainMaterialPointInput(
        strain_old=np.zeros((3, 3)), strain_new=strain, time=1., time_increment=1.,
        parameters=law.parameters, parameter_schema=law.parameter_schema,
        state_old=np.zeros(law.state_schema.size) if state is None else state,
        state_schema=law.state_schema, temperature=temperature)


def cone():
    return c.AssociatedDruckerPrager(
        young=20000., poisson=.25, pressure_slope=.18, intercept=10.,
        hardening=-500., mises_factor=.9, stress_unit="MPa")


def clay():
    return c.ModifiedCamClay(
        void_ratio=.7, preconsolidation_pressure=2., cohesion=.4, critical_state_slope=1.15,
        compression_index=.15, swelling_index=.025, shear_modulus=200., stress_unit="MPa")


def damage():
    return c.ThermalLemaitreDamage(
        young=200000., poisson=.25, yield_stress=300., hardening_strain=.2,
        hardening_stress=TemperaturePropertyTable([290., 410.], [600., 480.], unit="MPa"),
        secant_expansion=TemperaturePropertyTable(
            [285., 300., 350., 410.], [9.e-6, 1.e-5, 1.5e-5, 2.e-5], unit="1/K"),
        reference_temperature=300., expansion_reference_temperature=290.,
        critical_damage=.4, rupture_strain=.15, stress_unit="MPa")


@pytest.mark.parametrize("h", [-500., 0., 220.])
def test_cone_uniaxial_path_and_associated_flow(h):
    law = replace(cone(), hardening=h)
    # Prescribe a known plastic arc and construct the corresponding exact
    # uniaxial solution by adding its elastic and associated plastic strains.
    p = .003
    a, b = law.pressure_slope, law.mises_factor
    sigma = (law.intercept+h*p)/(a+b)
    pe = p*np.array([a+b, a-b/2, a-b/2])/np.sqrt(2*a*a+b*b)
    strain = np.diag(pe+sigma/law.young*np.array([1., -.25, -.25]))
    response = law.update(point(law, strain))
    np.testing.assert_allclose(response.cauchy_stress, np.diag([sigma, 0., 0.]), atol=1.e-12)
    np.testing.assert_allclose(response.state_new, np.r_[pe, 0., 0., 0., p], atol=1.e-13)
    # Unload to the plastic strain: no residual stress or state change.
    zero = law.update(point(law, np.diag(pe), state=response.state_new))
    np.testing.assert_allclose(zero.cauchy_stress, 0., atol=1.e-12)
    np.testing.assert_array_equal(zero.state_new, response.state_new)


def test_exhausted_cone_preserves_only_parallel_elasticity():
    law = replace(cone(), parallel_young=60., parallel_poisson=.2)
    failed = law.update(point(law, np.diag([.05, 0., 0.])))
    assert failed.state_new[-1] == pytest.approx(.02)
    # After reversal no cone strength is restored. Check the full supporting branch.
    reload = np.array([[-.02, .01, 0], [.01, 0, 0], [0, 0, 0]])
    updated = law.update(point(law, reload, state=failed.state_new))
    expected = 50*reload + 50/3*np.trace(reload)*np.eye(3)
    np.testing.assert_allclose(updated.cauchy_stress, expected)
    np.testing.assert_array_equal(failed.state_new, updated.state_new)


def test_clay_isotropic_compression_and_elastic_return():
    law = clay()
    v = -.05
    vy = -law.swelling_index*np.log(2.4/.4)/1.7
    pv = (v-vy)*(1-.025/.15)
    pressure = 2.4*np.exp(-1.7*(v-vy)/.15)-.4
    response = law.update(point(law, v/3*np.eye(3)))
    np.testing.assert_allclose(response.cauchy_stress, -pressure*np.eye(3), atol=1.e-12)
    assert response.state_new[-1] == pytest.approx(pv)
    unloaded = law.update(point(law, pv/3*np.eye(3), state=response.state_new))
    np.testing.assert_allclose(unloaded.cauchy_stress, 0., atol=1.e-12)
    np.testing.assert_array_equal(unloaded.state_new, response.state_new)


def test_clay_shear_on_cap_and_pressure_unit_scaling():
    law = clay()
    strain = np.array([[-.012, .003, .001], [.003, -.009, 0.], [.001, 0., -.011]])
    response = law.update(point(law, strain))
    s = response.cauchy_stress
    p = .4-np.trace(s)/3
    cap = 2.4*np.exp(-1.7*response.state_new[-1]/.125)
    assert c.von_mises(s)**2 == pytest.approx(1.15**2*p*(cap-p))
    pa = replace(law, stress_unit="Pa", preconsolidation_pressure=2.e6,
                 cohesion=.4e6, shear_modulus=200.e6)
    scaled = pa.update(point(pa, strain))
    np.testing.assert_allclose(scaled.cauchy_stress, 1.e6*s)
    np.testing.assert_allclose(scaled.consistent_tangent, 1.e6*response.consistent_tangent)
    np.testing.assert_allclose(scaled.state_new, response.state_new)


@pytest.mark.parametrize("law,temperature,is_symmetric", [
    (cone(), None, True),
    (clay(), None, False),
    (damage(), 330., False),
])
def test_active_tangent_declares_physical_symmetry(law, temperature, is_symmetric):
    strain = np.array([[-.012, .003, .001], [.003, -.009, 0.], [.001, 0., -.011]])
    if not isinstance(law, c.ModifiedCamClay):
        # Use smooth cone return and pre-critical damage at moderate mean pressure.
        strain += .011*np.eye(3)
    request = point(law, strain, temperature=temperature)
    response = law.update(request)
    assert np.linalg.norm(response.state_new) > 0.
    assert response.tangent_convention.symmetric is is_symmetric
    assert law.tangent_convention.symmetric is is_symmetric
    # Off-diagonal tensor components occur twice in the work product.
    weighted = np.diag([1., 1., 1., 2., 2., 2.]) @ response.consistent_tangent
    defect = np.linalg.norm(weighted-weighted.T)/np.linalg.norm(weighted)
    if is_symmetric:
        assert defect < 1.e-12
    else:
        assert defect > 1.e-4
    assert c.check_small_strain_material_tangent(law, request, relative_step=1.e-8).accepted


def test_thermal_reference_and_uniaxial_damage_after_threshold():
    law = replace(damage(), damage_threshold=.002)
    free = 1.5e-5*60 - 1.e-5*10
    expansion = law.update(point(law, free*np.eye(3), temperature=350.))
    np.testing.assert_allclose(expansion.cauchy_stress, 0., atol=1.e-12)
    # Independent uniaxial solution: triaxial factor = 1. Integrate
    # the calibration polynomial exactly by Simpson's 3-point formula.
    slope = (540.-300.)/(.2-540./200000.)
    def y(r):
        return 300.+slope*r

    integral = (.15-.002)/6*(y(.002)**2+4*y(.076)**2+y(.15)**2)
    for p in [.001, .008]:
        d = max(p-.002, 0.)*.4*y(p)**2/integral
        strain = np.diag(free + y(p)/law.young*np.array([1., -.25, -.25])
                         + p*np.array([1., -.5, -.5]))
        result = law.update(point(law, strain, temperature=350.))
        np.testing.assert_allclose(result.cauchy_stress, np.diag([(1-d)*y(p), 0., 0.]), atol=1.e-11)
        np.testing.assert_allclose(result.state_new[-3:], [p, p, d], atol=1.e-13)


@pytest.mark.parametrize("law,temperature,strain", [
    (cone(), None, [[.002, .0003, 0.], [.0003, -.0008, 0.], [0., 0., -.0008]]),
    (clay(), None, [[-.012, .003, .001], [.003, -.009, 0.], [.001, 0., -.011]]),
    (damage(), 330., [[.02, 0., 0.], [0., -.008, .002], [0., .002, -.009]]),
])
def test_tangent_with_history_and_trial_isolation(law, temperature, strain):
    e = np.asarray(strain)
    old = law.update(point(law, e, temperature=temperature)).state_new
    assert np.linalg.norm(old) > 0.
    trial = point(law, 1.2*e, temperature=temperature, state=old)
    assert c.check_small_strain_material_tangent(law, trial, relative_step=1.e-8).accepted
    np.testing.assert_array_equal(trial.state_old, old)


def test_outside_domains_fail_and_do_not_change_committed_state():
    with pytest.raises(ValueError, match="apex"):
        cone().update(point(cone(), .001*np.eye(3)))
    with pytest.raises(ValueError, match="deviatoric"):
        clay().update(point(clay(), np.eye(3), state=np.ones(7)))
    law = damage()
    with pytest.raises(ValueError, match="kelvin"):
        law.update(point(law, np.eye(3)))
    with pytest.raises(ValueError, match="covers"):
        law.update(point(law, np.eye(3), temperature=420.))
    trial = point(law, np.diag([.1, 0., 0.]), temperature=300.)
    with pytest.raises(ValueError, match="Critical damage"):
        law.update(trial)
    np.testing.assert_array_equal(trial.state_old, 0.)


@pytest.mark.parametrize("law,bad", [
    (cone(), dict(hardening=-1.e9)), (cone(), dict(parallel_poisson=.9, parallel_young=1.)),
    (cone(), dict(mises_factor=0.)), (clay(), dict(swelling_index=.15)),
    (clay(), dict(cohesion=0.)), (damage(), dict(rupture_strain=.21)),
    (damage(), dict(critical_damage=1.)), (damage(), dict(stress_unit="Pa")),
    (damage(), dict(damage_threshold=.16)),
])
def test_invalid_parameters(law, bad):
    with pytest.raises(ValueError):
        replace(law, **bad)


def test_wrong_state_or_temperature_is_not_silently_used():
    law = cone()
    with pytest.raises(ValueError, match="arc length"):
        law.update(point(law, np.zeros((3, 3)), state=np.r_[np.zeros(6), .021]))
    with pytest.raises(ValueError, match="temperature"):
        law.update(point(law, np.zeros((3, 3)), temperature=300.))
    request = point(damage(), np.zeros((3, 3)), temperature=320.)
    with pytest.raises(ValueError, match="parameters"):
        replace(damage(), expansion_reference_temperature=293.).update(request)
    with pytest.raises(ValueError, match="Invalid plastic state"):
        damage().update(replace(request, state_old=np.r_[np.zeros(7), .01, 0.]))


def _solid(law, increments, *, moves=(), temperature=None):
    from agentfem import fields, mesh, models, results, steps, studies, units
    from mpi4py import MPI

    domain = mesh.cuboid((0., 0., 0.), (1., 1., 1.), (1, 1, 1),
                         cell_type="hexahedron", comm=MPI.COMM_SELF)
    model = models.create(mesh=domain, study=studies.static_solid(dimension=3, nonlinear=True),
                          units=units.n_mm_mpa())
    u = model.field(fields.displacement(domain))
    model.material(law)
    for i, axis in enumerate("xyz"):
        model.fix(u, on=mesh.face(domain, axis=axis, value=0.), component=i)
        if i < len(moves):
            model.fix(u, on=mesh.face(domain, axis=axis, value=1.), component=i, value=moves[i])
    step = model.step(target=u, duration=1., temperature=temperature,
                      incrementation=steps.fixed(increments), progress=False,
                      material_points=(results.material_point("pt", cell=0),))
    return step.solve_result().histories


def test_global_step_rejects_inconsistent_stress_unit_before_solving():
    with pytest.raises(ValueError, match="stress_unit"):
        _solid(replace(cone(), stress_unit="Pa"), 1, moves=(.0001,))
    history = _solid(replace(cone(), stress_unit="N/mm^2"), 1, moves=(.0001,))
    assert history["pt.S"].values[-1, 0, 0] == pytest.approx(2.)


def test_cone_free_lateral_faces_use_equilibrium_not_prescribed_poisson_strain():
    # Independently invert uniaxial consistency at the prescribed strain.
    strain = .003
    history = _solid(cone(), 6, moves=(strain,))
    k = -500.*np.sqrt(.9**2+2*.18**2)/1.08
    sigma = (10.+k*strain)/(1.08+k/20000.)
    np.testing.assert_allclose(history["pt.S"].values[-1], np.diag([sigma, 0., 0.]), atol=1.e-7)
    assert history["pt.PBAR"].values[-1].item() > 0.


def test_clay_beyond_cap_under_triaxial_constraint():
    history = _solid(clay(), 5, moves=(-.015,)*3)
    initial = -.025*np.log(2.4/.4)/1.7
    assert history["pt.TRAP"].values[-1].item() == pytest.approx((-.045-initial)*(1-.025/.15))


def test_thermal_expansion_of_free_octant():
    from agentfem import histories

    path = histories.temperature(300.)
    path.record(0., 300.)
    path.record(1., 350.)
    history = _solid(damage(), 4, temperature=path)
    np.testing.assert_allclose(history["pt.E"].values[-1], .0008*np.eye(3), atol=1.e-11)
    np.testing.assert_allclose(history["pt.S"].values[-1], 0., atol=1.e-7)
    np.testing.assert_array_equal(history["pt.D"].values, 0.)
