# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Planar, associated, rate-independent material provider acceptance."""
import numpy as np
import pytest
from agentfem import constitutive as mat, fields, mesh, models, studies, steps, solvers


def request(law, strain, state=None):
    return mat.SmallStrainMaterialPointInput(
        strain_old=np.zeros((3,3)), strain_new=strain, time=1., time_increment=1.,
        state_old=law.state_schema.initial_state() if state is None else state,
        parameters=law.parameters, parameter_schema=law.parameter_schema, state_schema=law.state_schema)


@pytest.mark.parametrize("a", [-.28, 0., .35])
def test_signed_biaxial_yield_and_unloading(a):
    law = mat.PlaneStressDruckerPrager(20000., .25, a, 12.)
    for sign in (-1., 1.):
        strain = np.diag([sign*.02, sign*.02, 0.])
        point = request(law, strain)
        r = law.update(point)
        s = sign*12./(1.+2*a*sign)
        np.testing.assert_allclose(r.cauchy_stress, np.diag([s,s,0.]), rtol=1.e-11)
        assert r.dissipation_density_increment > 0.
        pe = r.state_new.reshape((3,3))
        np.testing.assert_allclose(np.sum(pe*r.cauchy_stress), r.dissipation_density_increment)
        released = law.update(request(law, .999*strain, r.state_new))
        assert released.dissipation_density_increment == 0.
        np.testing.assert_array_equal(released.state_new, r.state_new)
        assert abs(released.cauchy_stress[0,0]) < abs(s)


def test_peak_strength_is_only_active_before_first_yield():
    law = mat.PlaneStressDruckerPrager(20000., .25, .1, 12., initial_intercept=18.)
    def load(s, state=None):
        return law.update(request(law, np.diag([s,s,0.])*.75/20000., state))
    before = load(13.)
    assert before.cauchy_stress[0,0] == pytest.approx(13.)
    for strength in (13.,16.):
        trial = request(law, np.diag([strength,strength,0.])*.75/20000.)
        assert mat.check_small_strain_material_tangent(law,trial,relative_step=1.e-9).accepted
    after = load(16., before.state_new)
    assert after.cauchy_stress[0,0] == pytest.approx(10.)
    unloaded = load(14., after.state_new)
    assert unloaded.cauchy_stress[0,0] == pytest.approx(8.)
    assert load(17., unloaded.state_new).cauchy_stress[0,0] == pytest.approx(10.)
    assert load(13., before.state_new).cauchy_stress[0,0] == pytest.approx(13.)
    with pytest.raises(ValueError, match="initial_intercept"):
        mat.PlaneStressDruckerPrager(20000., .25, .1, 12., initial_intercept=10.)


def test_planar_dp_shear_tangent_and_j2_limit():
    strain = np.array([[.002,.001,0.],[.001,-.001,0.],[0.,0.,0.]])
    for a in (0.,.2):
        law = mat.PlaneStressDruckerPrager(20000., .25, a, 12.)
        point = request(law, strain)
        assert mat.check_small_strain_material_tangent(law, point, relative_step=1.e-8).accepted
        s = law.update(point).cauchy_stress
        assert mat.von_mises(s)+a*np.trace(s) == pytest.approx(12.,rel=1.e-10)
    with pytest.raises(ValueError):
        mat.PlaneStressDruckerPrager(20000., .25, .5, 12.)


def test_planar_dp_uniaxial_free_contraction_and_wrong_plane_rejected():
    for assumption in ("plane_stress", "plane_strain"):
        domain = mesh.rectangle((0.,0.), (2.,1.), (2,1), cell_type="quadrilateral")
        model = models.create(study=studies.static_solid(
            dimension=2, nonlinear=True, assumption=assumption), mesh=domain)
        u = model.field(fields.displacement(domain))
        law = model.material(mat.PlaneStressDruckerPrager(20000., .25, .1, 12.))
        model.fix(u, on=mesh.face(domain, axis="x", value=0., tag=1), component=0)
        model.fix(u, on=mesh.face(domain, axis="x", value=2., tag=2), component=0, value=.002)
        model.fix(u, on=mesh.face(domain, axis="y", value=0., tag=3), component=1)
        if assumption == "plane_strain":
            with pytest.raises((ValueError, NotImplementedError, RuntimeError)):
                model.step(target=u,material=law)
            continue
        step = model.step(target=u, material=law, incrementation=steps.fixed(6), progress=False,
                          solver_options=solvers.newton(relative_tolerance=1.e-9,absolute_tolerance=1.e-9))
        step.solve()
        stress = step.response.cauchy_stress.values
        np.testing.assert_allclose(stress[:,0,0], 12./1.1, rtol=1.e-7)
        np.testing.assert_allclose(stress[:,1:,1:], 0., atol=1.e-7)
