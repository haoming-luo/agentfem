"""NUMISHEET '93, mild steel: component checks before any flange-angle comparison."""
import numpy as np
import pytest

from agentfem.boundary_models import frictionless_penalty_contact_law, rigid_cylinder, rigid_plane
from agentfem.constitutive._hill48 import Hill48


def test_rotated_hill_point_load_unload_reverse():
    from agentfem.constitutive._hill48 import hill_point_trial
    from scipy.spatial.transform import Rotation
    opts = dict(law=Hill48([1.,1.0402,1.24897,1.07895,1.,1.]),
                young=206000., poisson=.3, strength=lambda p: 167.+2000*p)
    old, p = np.eye(3), 0.
    history = []
    Q = Rotation.from_rotvec([.24,-.51,.17]).as_matrix()
    for shear in (.012,.0115,-.012):
        F = np.eye(3)
        F[0,1] = shear
        before = old.copy()
        P,fp,new = hill_point_trial(F,old,p,**opts)
        Pr,fpr,pr = hill_point_trial(Q@F,old,p,**opts)
        np.testing.assert_allclose(Pr,Q@P,atol=1e-6)
        np.testing.assert_allclose(fpr,fp,atol=1e-10)
        np.testing.assert_allclose(pr,new,atol=1e-10)
        np.testing.assert_array_equal(old,before)
        np.testing.assert_allclose(np.linalg.det(fp),1.,atol=1e-12)
        history.append((new,P[0,1]))
        old,p = fp,new
    assert history[0][0] > 0 and history[1][0] == history[0][0] < history[2][0]
    assert history[0][1] > history[1][1] > 0 > history[2][1]


def test_material_axes_shear_and_associated_flow():
    ratios = [1., 1.0402, 1.24897, 1.07895, 1., 1.]
    law = Hill48(ratios)
    for (i,j), r in zip([(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)], ratios):
        s = np.zeros((3,3))
        s[i,j] = s[j,i] = 167*r/(1 if i == j else np.sqrt(3))
        np.testing.assert_allclose(law.response(s)[0],167.)
    s = np.array([[120.,35.,11.],[35.,50.,-13.],[11.,-13.,20.]])
    v,n = law.response(s)
    for i,j in zip(*np.triu_indices(3)):
        perturb = np.zeros_like(s)
        perturb[i,j] = perturb[j,i] = 1.
        fd = (law.response(s+1e-4*perturb)[0]-law.response(s-1e-4*perturb)[0])/2e-4
        np.testing.assert_allclose(fd, (n*perturb).sum(), atol=1e-8)
    np.testing.assert_allclose(law.response(s+200*np.eye(3))[0],v)
    dev = s - np.trace(s)/3*np.eye(3)
    np.testing.assert_allclose(Hill48(np.ones(6)).response(s)[0], np.sqrt(1.5*(dev*dev).sum()))
    with pytest.raises(ValueError):
        Hill48([.01,1,1,1,1,1])


@pytest.mark.parametrize("shear", [.0115, -.012])
def test_hill_tangent_after_prior_plastic_shear(shear):
    from agentfem.constitutive._hill48 import hill_point_trial
    opts = dict(law=Hill48([1.,1.0402,1.24897,1.07895,1.,1.]),
                young=206000.,poisson=.3,strength=lambda p: 167.+2000*p)
    F = np.eye(3)
    F[0,1] = .012
    _,old,p = hill_point_trial(F,np.eye(3),0.,**opts)
    F[0,1] = shear
    _,_,_,A = hill_point_trial(F,old,p,tangent=True,**opts)
    # Independent oracle: fully resolve both perturbed incremental problems.
    for d in np.eye(9).reshape(9,3,3):
        plus = hill_point_trial(F+2e-6*d,old,p,**opts)[0]
        minus = hill_point_trial(F-2e-6*d,old,p,**opts)[0]
        np.testing.assert_allclose(A@d.ravel(),((plus-minus)/4e-6).ravel(),
                                   rtol=3e-5,atol=.005)


def test_punch_corner_quarter_arc_force_and_moment():
    # Published 5 mm radius, centre (20,6) mm in the x,z plane.
    c = np.array([.020,0.,.006])
    R, width, delta, k = .005,.005,1e-5,1e9
    tool = rigid_cylinder(c,[0.,1.,0.],R)
    xi,w = np.polynomial.legendre.leggauss(10)
    theta = (xi+1)*np.pi/4
    radial = np.column_stack((np.cos(theta), np.zeros(len(xi)), -np.sin(theta)))
    result = tool.project(c+(R-delta)*radial)
    assert np.all(result.valid)
    np.testing.assert_allclose(result.signed_gaps,-delta,atol=1e-15)
    response = frictionless_penalty_contact_law(k).evaluate(result)
    forces = response.surface_generalized_tractions * (w*R*width*np.pi/4)[:,None]
    expected = k*delta*R*width*np.array([1.,0.,-1.])
    np.testing.assert_allclose(forces.sum(axis=0),expected,atol=1e-12)
    np.testing.assert_allclose(np.cross(result.closest_points,forces).sum(axis=0),
                               np.cross(c,expected),atol=1e-12)


def test_holder_load_control_and_complete_release():
    """Two-pad scalar equilibrium check, not the die/blank structural solve."""
    from scipy.optimize import brentq
    k, area, gap = 1e10, 1e-4, 1e-4
    target = 2450.*.5*(5./35.)
    law = frictionless_penalty_contact_law(k)
    points = np.array([[-.005,0.,0.],[.005,0.,-gap]])

    def contact(travel):
        plane = rigid_plane(point=[0.,0.,-travel], normal=[0.,0.,-1.])
        return law.evaluate(plane.project(points))

    travel = brentq(lambda d: area*sum(contact(d).pressures)-target, 0., .001)
    np.testing.assert_allclose(travel, (target/(k*area)+gap)/2)
    np.testing.assert_allclose(area*contact(travel).pressures,[137.5,37.5])
    assert not contact(-gap).active.any()


def test_hill_shell_layer_plane_stress_and_condensed_tangent():
    from dataclasses import replace
    from agentfem.constitutive._hill48 import HillPointMaterial
    from agentfem.constitutive._surface_material import reduce_surface_material
    from agentfem.constitutive.user_material import MaterialPointInput
    law = HillPointMaterial(young=206000.,poisson=.3,
        ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
        plastic_strain=[0.,.01,.02],yield_stress=[167.,194.1,219.13])
    F = np.eye(3); F[0,1] = .012
    point = MaterialPointInput(np.eye(3), F,1.,.1,np.empty(0),
        law.state_schema.initial_state(),state_schema=law.state_schema)
    loaded = reduce_surface_material(law,point)
    F = np.diag([1.002,1.,1.]); F[0,1] = -.009
    point = replace(point,deformation_gradient_old=loaded.deformation_gradient,
                    deformation_gradient_new=F,state_old=loaded.material_response.state_new)
    rev = reduce_surface_material(law,point)
    assert rev.material_response.state_new[-1] > loaded.material_response.state_new[-1] > 0
    np.testing.assert_allclose(rev.first_piola[:,2],0.,atol=1e-5)
    for r,c in np.ndindex(3,2):
        delta = np.zeros((3,3)); delta[r,c] = 1e-6
        up,lo = [reduce_surface_material(law,replace(point,deformation_gradient_new=F+s*delta))
                 for s in (1,-1)]
        fd = ((up.first_piola-lo.first_piola)[:,:2]/2e-6).ravel()
        np.testing.assert_allclose(rev.tangent[:,2*r+c],fd,rtol=2e-5,atol=.02)
