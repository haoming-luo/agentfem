"""Physical time, prior thickness history and fixed-state Schur derivative."""
from dataclasses import replace

import numpy as np
import pytest
from mpi4py import MPI

from agentfem import constitutive as c, elements, fields, mesh, models, results, studies, steps
from test_small_strain_material_step import LinearBatchMaterial
from test_small_strain_physical_time import RelaxingMaterial, KelvinVoigtMaterial


policy = c.PlaneStressReduction(symmetry="reflection_symmetric")


def point(law, strain):
    return c.SmallStrainMaterialPointInput(
        strain_old=np.zeros((3,3)), strain_new=strain, time=1., time_increment=1.,
        parameters=law.parameters, state_old=law.state_schema.initial_state(),
        state_schema=law.state_schema, parameter_schema=law.parameter_schema)


@pytest.mark.parametrize("axis", [None,0,1,2])
@pytest.mark.parametrize("nu", [-.15,.31])
def test_scalar_elimination_and_tangent(axis,nu):
    E = 1234.
    law = c.SmallStrainPlaneStress(LinearBatchMaterial(E,nu), reduction=policy, embedded_axis=axis)
    i,j,n = np.roll(np.arange(3), -(law.axis+1))
    eps = np.zeros((3,3))
    eps[i,i],eps[j,j],eps[i,j],eps[j,i] = .01,.005,.002,.002
    request = point(law,eps)
    out = c.validated_small_strain_update(law,request)
    assert out.state_new[-1] == pytest.approx(-nu*.015/(1-nu))
    assert out.cauchy_stress[i,i] == pytest.approx(E*(.01+nu*.005)/(1-nu**2))
    assert out.cauchy_stress[i,j] == pytest.approx(E*.002/(1+nu))
    np.testing.assert_allclose(out.cauchy_stress[n,:],0.,atol=1.e-11)
    # Evaluate an independent directional derivative of the reduced law.
    direction = eps.copy()
    direction[i,i] *= -2.
    plus,minus = [law.update(replace(request,strain_new=eps+s*direction)).cauchy_stress
                  for s in (1.e-6,-1.e-6)]
    C = c.small_strain_matrix_to_tensor(out.consistent_tangent,out.tangent_convention)
    np.testing.assert_allclose((plus-minus)/2.e-6, np.einsum("ijkl,kl->ij",C,direction),
                               atol=2.e-8,rtol=2.e-8)
    np.testing.assert_equal(request.state_old,0.)


def test_rate_uses_committed_transverse_strain():
    law = c.SmallStrainPlaneStress(KelvinVoigtMaterial(),reduction=policy)
    request = point(law, np.diag([.006,.001,0.]))
    first = law.update(request)
    held = law.update(replace(request, strain_old=request.strain_new, time=2.,
                              state_old=first.state_new))
    # At constant in-plane strains, thickness rate need not vanish. Evaluate
    # the full 3D update with both accepted and trial normal strains restored.
    old, new = request.strain_new.copy(), request.strain_new.copy()
    old[2,2],new[2,2] = first.state_new[-1],held.state_new[-1]
    oracle = law.material.update(replace(point(law.material,new),strain_old=old,
                                         state_old=first.state_new[:-1],time=2.))
    np.testing.assert_allclose(held.cauchy_stress,oracle.cauchy_stress)
    assert abs(new[2,2]-old[2,2]) > 1.e-7
    assert held.state_new[-2] == 2.


def test_failed_local_solve_and_invalid_symmetry():
    class Broken(LinearBatchMaterial):
        def update(self,p):
            out = super().update(p)
            C = out.consistent_tangent.copy()
            C[2,2] = 0.
            return replace(out,consistent_tangent=C)
    law = c.SmallStrainPlaneStress(Broken(),reduction=policy)
    request = point(law, np.diag([.006,.001,0.]))
    with pytest.raises(RuntimeError,match="stiffness"):
        law.update(request)
    np.testing.assert_equal(request.state_old,0.)
    with pytest.raises(TypeError,match="three-dimensional"):
        c.SmallStrainPlaneStress(law,reduction=policy)
    with pytest.raises(ValueError,match="transverse shear"):
        law.update(replace(request,strain_new=np.ones((3,3))))
    with pytest.raises(ValueError,match="embedded_axis"):
        c.SmallStrainPlaneStress(Broken(),reduction=policy,embedded_axis=True)


def test_reflection_violation_and_transverse_deformation_are_rejected():
    class Coupled(LinearBatchMaterial):
        def update(self,p):
            out = super().update(p)
            C = out.consistent_tangent.copy()
            C[0,4],C[4,0] = 1.,.5
            return replace(out,consistent_tangent=C)
    law = c.SmallStrainPlaneStress(Coupled(),reduction=policy)
    with pytest.raises(ValueError,match="reflection symmetry"):
        law.update(point(law,np.zeros((3,3))))
    slab = c.SmallStrainPlaneStress(LinearBatchMaterial(),reduction=policy,embedded_axis=1)
    with pytest.raises(ValueError,match="Normal strain"):
        slab.update(point(slab,np.diag([0.,.01,0.])))


def test_embedded_condensation_rejects_axisymmetric_study():
    domain = mesh.rectangle((1.,0.),(2.,1.),(1,1),cell_type="quadrilateral",comm=MPI.COMM_SELF)
    model = models.create(mesh=domain,study=studies.static_solid(
        dimension=2,assumption="axisymmetric",nonlinear=True))
    u = model.field(fields.displacement(domain))
    parent = RelaxingMaterial()
    law = model.material(c.SmallStrainPlaneStress(parent,reduction=policy,embedded_axis=0))
    with pytest.raises((ValueError,NotImplementedError)):
        model.step(target=u,material=law,duration=1.,incrementation=steps.fixed(1))
    assert not parent.calls


def test_reduction_preserves_temperature_and_stress_units():
    from test_pressure_damage_materials import _solid, cone, damage

    law = c.SmallStrainPlaneStress(damage(), reduction=policy)
    assert law.stress_unit == "MPa" and law.requires_temperature
    request = point(law, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="temperature"):
        law.update(request)
    response = law.update(replace(request, temperature=300., temperature_increment=0.))
    np.testing.assert_allclose(response.cauchy_stress, 0., atol=1.e-10)
    solid = c.SmallStrainPlaneStress(
        replace(cone(), stress_unit="Pa"), reduction=policy, embedded_axis=2)
    with pytest.raises(ValueError, match="stress_unit"):
        _solid(solid, 1, moves=(.0001,))


def test_true_plane_stress_time_step_and_public_serendipity():
    domain = mesh.rectangle((0.,0.),(1.,1.),(1,1),cell_type="quadrilateral",comm=MPI.COMM_SELF)
    model = models.create(mesh=domain,study=studies.static_solid(
        dimension=2,assumption="plane_stress",nonlinear=True))
    u = model.field(fields.displacement(domain,element=elements.quad8_displacement_element()))
    assert u.space.dofmap.index_map.size_global == 8
    law = model.material(c.SmallStrainPlaneStress(RelaxingMaterial(),reduction=policy))
    for i,axis in enumerate("xy"):
        model.fix(u,on=mesh.face(domain,axis=axis,value=0.,tag=2*i+1),component=i)
        model.fix(u,on=mesh.face(domain,axis=axis,value=1.,tag=2*i+2),component=i,
                  value=.02 if i==0 else 0.)
    step = model.step(target=u,material=law,duration=2.,time_unit="s",
                      incrementation=steps.fixed(2),quadrature_degree=4,progress=False,
                      material_points=(results.material_point("sample",cell=0),))
    result = step.solve_result()
    np.testing.assert_allclose(result.histories["sample.AGE"].values.ravel(), [1.,2.])
    stress = result.histories["sample.S"].values
    # First unit step: K=1000; 2G=200+400/(1+dt)=400.
    normal = -(1000.-400./3)*.01/(1000.+800./3)
    assert stress[0,0,0] == pytest.approx(400.*(.01-normal))
    np.testing.assert_allclose(stress[:,2,2],0.,atol=1.e-10)
    assert result.histories["sample.EPS_NORMAL"].values.ravel()[0] == pytest.approx(normal)
