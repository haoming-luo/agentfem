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


def test_punch_flat_radius_flat_gap_and_sliding_work():
    from agentfem.boundary_models._rounded_corner import rounded_corner_gap
    c, R, over = np.array([.020,.006]), .005, 1e-5
    theta = np.linspace(0.,np.pi/2,51)
    arc_n = np.column_stack((np.cos(theta),-np.sin(theta)))
    normal = np.vstack(([1.,0.],arc_n,[0.,-1.]))
    r = R-over
    stations = c+np.vstack(([r,.001],r*arc_n,[-.001,-r]))
    gaps,n = rounded_corner_gap(stations,center=c,outward_axes=[[1,0],[0,-1]],radius=R)
    np.testing.assert_allclose(gaps,-over,atol=1e-15)
    np.testing.assert_allclose(n,normal,atol=1e-14)
    # A constant normal pressure and fully sliding Coulomb traction give
    # mu*p*distance per area. Trapezoidal integration on chords converges
    # to the analytic sum of the two straight lengths and quarter-circle.
    pressure = -1e9*gaps
    traction = .144*pressure[:,None]*np.column_stack((-n[:,1],n[:,0]))
    work = -np.sum(.5*(traction[:-1]+traction[1:])*np.diff(stations,axis=0))
    np.testing.assert_allclose(work, .144*1e9*over*(.002+np.pi*r/2),rtol=2e-4)

    from agentfem.boundary_models._rounded_corner import project_rounded_corner
    from agentfem.boundary_models import penalty_coulomb_friction_law, tangential_contact_state
    state = tangential_contact_state()
    normal_law = frictionless_penalty_contact_law(1e9)
    kt = 1e8
    friction = penalty_coulomb_friction_law(.144,kt)
    previous = stations[0]
    length = 0.
    for i,station in enumerate(stations):
        proj = project_rounded_corner(station[None,:],center=c,outward_axes=[[1,0],[0,-1]],
                                      radius=R,name="punch")
        step = station-previous
        response = friction.evaluate(point_ids=[1], normal_response=normal_law.evaluate(proj),
            relative_displacement_increment=step[None,:],accepted=state.accepted)
        state.begin(response)
        state.commit()
        # Integrate projected slip in the current contact tangent.
        length += abs(step @ np.array([n[i,1],-n[i,0]]))
        if i:
            assert response.sliding[0]
        previous = station
    limit = .144*1e9*over
    # One reversible tangential spring stays loaded, not dissipated slip.
    np.testing.assert_allclose(state.accepted.cumulative_dissipation_densities,
                               limit*(length-limit/kt),rtol=1e-10)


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


@pytest.mark.parametrize("stretches",[(1.,1.,1.),(1.,1.+1e-9,1.),(.98,1.02,1.01)])
def test_elastic_hill_tangent_rotated_with_history(stretches):
    from agentfem.constitutive._hill48 import hill_point_trial
    old = np.eye(3); old[0,1] = .018
    rot = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    F = rot @ np.diag(stretches) @ old
    opts = dict(law=Hill48(np.ones(6)),young=206000.,poisson=.3,strength=lambda p: 1e6)
    A = hill_point_trial(F,old,.02,tangent=True,**opts)[3]
    for H in np.eye(9).reshape(9,3,3):
        diff = (hill_point_trial(F+1e-6*H,old,.02,**opts)[0]-
                hill_point_trial(F-1e-6*H,old,.02,**opts)[0])/2e-6
        np.testing.assert_allclose(A@H.ravel(),diff.ravel(),rtol=2e-7,atol=1e-4)


def test_hill_roundoff_at_first_yield_after_history():
    from agentfem.constitutive._hill48 import hill_point_trial
    F = np.array([[.9985050278545023,-4.1197376648701086e-7,-.02117249499018276],
                  [0.,1.,-3.0676187397989426e-6],
                  [.021131287913809957,3.0575137319728723e-6,1.000452162979879]])
    old = np.array([[.9996311701919388,2.9321946657897656e-8,-8.748918435609744e-20],
                    [2.9335074654778724e-8,1.0001401578654352,-3.9952355128957753e-16],
                    [-8.753895211720469e-20,-3.995212816627459e-16,1.000228775963496]])
    p = .00039299105142916375
    for stress_unit in (1.,1e6):
        opts = dict(law=Hill48([1.,1.0402,1.24897,1.07895,1.,1.]),
                    young=206000.*stress_unit,poisson=.3,
                    strength=lambda a, unit=stress_unit: unit*(167.+2710.*a))
        P,fp,new,A = hill_point_trial(F,old,p,tangent=True,**opts)
        np.testing.assert_array_equal(fp,old)
        assert new == p and np.isfinite(A).all() and np.isfinite(P).all()
        loaded = F.copy()
        loaded[0,0] -= 1e-6
        assert hill_point_trial(loaded,old,p,**opts)[2] > p


def test_hill_small_positive_plastic_increment_at_draw_bend_shoulder():
    from agentfem.constitutive._hill48 import hill_point_trial
    F = np.array([[1.0013140454161997,3.5325470794681062e-6,-.012205204010502103],
                  [0.,1.,5.2049987720550465e-6],
                  [.012231571515798284,-5.166246103780091e-6,.9991555203761804]])
    old = np.array([[1.0004821176206933,6.547246444396754e-7,8.770709923181316e-20],
                    [6.547644158629378e-7,.9998250633275849,4.207082608878989e-17],
                    [8.796181992993597e-20,4.2084747792510234e-17,.9996929976715759]])
    p = .0005177359082696718
    law = Hill48([1.,1.0402,1.24897,1.07895,1.,1.])
    P,fp,new,A = hill_point_trial(F,old,p,law=law,young=206000.,poisson=.3,
                                  strength=lambda a:167.+2710.*a,tangent=True)
    fe = F@np.linalg.inv(fp)
    mandel = fe.T@(P@F.T)@np.linalg.inv(fe.T)
    assert new > p and np.isfinite(A).all()
    np.testing.assert_allclose(np.linalg.det(fp),1.,rtol=0,atol=1e-12)
    np.testing.assert_allclose(law.response(.5*(mandel+mandel.T))[0],167.+2710.*new,rtol=0,atol=1e-8)


def test_hill_batched_tangent_matches_scalar_anisotropic_update():
    from agentfem.constitutive._hill48 import hill_point_trial
    class ScalarReference(Hill48):
        pass
    ratios = [1.,1.0402,1.24897,1.07895,1.05,.95]
    opts = dict(young=206000.,poisson=.3,strength=lambda p:167.+2710.*p,tangent=True)
    fp,p = np.eye(3),0.
    for shear in (.013,-.008,.02):
        F = np.array([[1.006,shear,.004],[0.,.997,.003],[.002,0.,1.]])
        candidate = hill_point_trial(F,fp,p,law=Hill48(ratios),**opts)
        reference = hill_point_trial(F,fp,p,law=ScalarReference(ratios),**opts)
        for a,b in zip(candidate[:3],reference[:3],strict=True):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(candidate[3],reference[3],rtol=2e-7,atol=.001)
        fp,p = candidate[1:3]


@pytest.mark.parametrize("nu",[-.2,.0,.3,.48])
def test_hencky_transverse_guess_elastic_traction_and_rotation(nu):
    from agentfem.constitutive._hill48 import HillPointMaterial, hill_point_trial
    law = HillPointMaterial(young=206000.,poisson=nu,ratios=[1.]*6,
        plastic_strain=[0.,1.],yield_stress=[1e8,1e8])
    fp = np.array([[1.,.05,-.08],[0.,1.,.03],[0.,0.,1.]])
    old = np.r_[fp.ravel(),.1]
    T = np.array([[1.02,-.05],[.07,.99],[-.03,.04]])
    c = law._surface_normal_guess(T,old)
    rot = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    np.testing.assert_allclose(law._surface_normal_guess(rot@T,old),rot@c,rtol=1e-13,atol=1e-14)
    P,_,_ = hill_point_trial(np.column_stack((T,c)),fp,.1,law=law.law,young=law.young,
                             poisson=nu,strength=lambda p:1e8)
    np.testing.assert_allclose(P[:,2],0.,atol=1e-8)


def test_hill_mixed_point_batch_matches_independent_histories():
    from agentfem.constitutive._hill48 import HillPointMaterial
    from agentfem.constitutive.user_material import (MaterialPointBatchInput,MaterialPointInput,
        validated_material_batch_update,validated_material_update)
    law = HillPointMaterial(young=206000.,poisson=.3,ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
        plastic_strain=[0.,.01,.02],yield_stress=[167.,194.1,219.13])
    rot = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    points = []
    for shear,angle in ((.0001,False),(.014,True),(0.,True),(-.01,False),(.0004,True)):
        old = law.state_schema.initial_state()
        old[1] = .009
        old[9] = .02
        ref = old[:9].reshape(3,3)
        F = ref.copy()
        F[1,0] += shear
        points.append(MaterialPointInput(ref,rot@F if angle else F,1.,.1,np.empty(0),old,
                                         state_schema=law.state_schema))
    original = [p.state_old.copy() for p in points]
    result = validated_material_batch_update(law,MaterialPointBatchInput(tuple(points)))
    from agentfem.constitutive.material_array_batch import (
        MaterialPointArrayBatchInput, validated_material_array_batch_update)
    request = MaterialPointArrayBatchInput(np.stack([p.deformation_gradient_old for p in points]),
        np.stack([p.deformation_gradient_new for p in points]),np.stack(original),law.state_schema,1.,.1)
    arrays = validated_material_array_batch_update(law,request)
    for i,(p,r) in enumerate(zip(points,result.responses,strict=True)):
        other = validated_material_update(law,p)
        for field in ("cauchy_stress","consistent_tangent","state_new"):
            np.testing.assert_array_equal(getattr(arrays,field)[i],getattr(r,field))
        np.testing.assert_allclose(r.cauchy_stress,other.cauchy_stress,rtol=1e-10,atol=1e-8)
        np.testing.assert_allclose(r.consistent_tangent,other.consistent_tangent,rtol=1e-9,atol=1e-6)
        np.testing.assert_array_equal(r.state_new,other.state_new)
        np.testing.assert_array_equal(p.state_old,original[i])


def test_bounded_hill_jacobian_matches_independent_scalar_residual_at_table_knot():
    from agentfem.constitutive._hill48 import _central_matrix, _hill_partials
    young,nu = 206000.,.3
    mu,bulk = young/(2*(1+nu)),young/(3*(1-2*nu))
    law = Hill48([1.,1.04,1.25,1.08,1.,1.])
    def strength(p):
        return np.interp(p,[0.,.01,.1],[167.,190.,240.])
    F = np.array([[1.008,.01,0.],[.002,.995,.003],[0.,0.,1.]])
    old = np.eye(3); old[1,2] = -.004
    p = .009
    x = np.array([.001,-.0003,.0005,0.,-.0002,.001])
    def residual(v):
        a,b,c,d,e,m = v
        lam,V = np.linalg.eigh([[a,c,d],[c,b,e],[d,e,-a-b]])
        _,s,Vt = np.linalg.svd(F@np.linalg.inv(((V*np.exp(lam))@V.T)@old))
        h = np.log(s)
        M = (Vt.T*(2*mu*(h-h.mean())+bulk*h.sum()))@Vt
        q,n = law.response((M+M.T)/2)
        return np.r_[v[:5]-m*n[[0,1,0,0,1],[0,1,1,2,2]],(q-strength(p+m))/young]
    J = _hill_partials(x,F,old,p,law,mu,bulk,young,strength,with_stress=False)
    np.testing.assert_allclose(J,_central_matrix(residual,x),rtol=2e-7,atol=1e-8)


def test_refined_hill_lanes_match_scalar_return_and_directional_derivative():
    from agentfem.constitutive import _hill48_points as kernels
    from agentfem.constitutive._hill48 import HillPointMaterial, hill_point_trial
    material = HillPointMaterial(young=206000.,poisson=.3,ratios=[1.,1.04,1.25,1.08,1.,1.],
                                plastic_strain=[0.,.02,.1],yield_stress=[167.,210.,310.])
    F = np.array([[1.003,.002,0.],[0.,.999,.001],[0.,0.,1.]])
    old = np.eye(3)
    ids,x = kernels._refine_returns(np.stack([F,F]),np.stack([old,old]),np.array([.001,.1]),material)
    np.testing.assert_array_equal(ids,[0])
    args = dict(law=material.law,young=material.young,poisson=material.poisson,
                strength=lambda p:np.interp(p,material._ep,material._sy))
    def reference(g):
        return hill_point_trial(g,old,.001,**args)
    _,fp,P = kernels._evaluate(x,F[None],old[None],np.array([.001]),material)
    stress,history,plastic = reference(F)
    np.testing.assert_allclose(P[0],stress,rtol=0,atol=1e-7)
    np.testing.assert_allclose(fp[0],history,rtol=0,atol=1e-12)
    assert abs(.001+x[0,5]-plastic)<1e-12
    direction = np.array([[.3,.2,0.],[-.1,-.2,.3],[0.,0.,.1]])
    h = 1e-6
    difference = (reference(F+h*direction)[0]-reference(F-h*direction)[0])/(2*h)
    A = kernels._plastic_tangent(x,F[None],old[None],np.array([.001]),material)[0]
    np.testing.assert_allclose((A@direction.ravel()).reshape(3,3),difference,rtol=1e-5,atol=.002)


def test_hill_restart_identity_includes_direction_and_hardening():
    import json
    from agentfem.constitutive._hill48 import HillPointMaterial
    from agentfem.constitutive.quadrature import _material_record
    params = dict(young=206000., poisson=.3, ratios=[1.]*6,
                  plastic_strain=[0., .01], yield_stress=[167., 194.1])
    def record(**changes):
        return _material_record(HillPointMaterial(**(params | changes)))
    frozen = record()
    assert json.loads(json.dumps(frozen, allow_nan=False)) == record()
    assert record(ratios=[1., 1.01, 1., 1., 1., 1.]) != frozen
    assert record(yield_stress=[167., 195.]) != frozen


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


def test_hill_bending_five_layers_have_distinct_reversed_histories():
    from agentfem.constitutive._hill48 import HillPointMaterial
    from agentfem.constitutive._surface_material import integrate_surface_section
    from agentfem.constitutive.user_material import MaterialPointInput
    law = HillPointMaterial(young=206000.,poisson=.3,
        ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
        plastic_strain=[0.,.01,.02],yield_stress=[167.,194.1,219.13])
    t = .78  # mm; curvature in inverse mm, stress in MPa
    z = .5*t*np.polynomial.legendre.leggauss(5)[0]
    old = [(np.eye(3),law.state_schema.initial_state()) for _ in z]
    history = []
    for station,k in enumerate((.02,-.02),1):
        requests = [MaterialPointInput(f,np.diag([1+k*y,1.,1.]),station,1.,
                    np.empty(0),s,state_schema=law.state_schema) for y,(f,s) in zip(z,old)]
        section = integrate_surface_section(law,requests,thickness=t)
        old = [(r.deformation_gradient,r.material_response.state_new)
               for r in section.point_responses]
        history.append(np.array([s[-1] for _,s in old]))
        assert np.sign(section.resultants.reshape(2,3,2)[1,0,0]) == np.sign(k)
        for response in section.point_responses:
            np.testing.assert_allclose(response.first_piola[:,2],0.,atol=1e-5)
    assert history[0][2] == history[1][2] == 0.
    active = [0,1,3,4]
    assert np.all(history[1][active] > history[0][active])
    assert history[0][0] > history[0][1] > 0 and history[0][4] > history[0][3] > 0


def test_refined_draw_bend_layer_repeated_equilibrium():
    """First rejected layer at 1.90625 mm; no flange measurement is an input."""
    from agentfem.constitutive._hill48 import HillPointMaterial
    from agentfem.constitutive._surface_material import reduce_surface_material
    from agentfem.constitutive.user_material import MaterialPointInput
    old = np.array([[.9989895731064306,-4.615122980880074e-5,-.062067339626772355],
                    [0.,1.,-2.7388580991934734e-5],
                    [.06214971315175315,2.4581482220957932e-5,.9976655075817047]])
    trial = old.copy()
    trial[:,2] = [-.06209252883188163,-2.7399696283506786e-5,.9980703968721437]
    state = np.array([1.0000350456111151,-9.493742446974958e-7,-6.615072942207888e-19,
                      -9.493742446951769e-7,.999984628175114,-3.404265368673222e-18,
                      -6.615072942212586e-19,-3.4042653685936e-18,.9999803271404165,
                      3.6444846271274986e-5])
    law = HillPointMaterial(young=206000.,poisson=.3,ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
                            plastic_strain=[0.,.01],yield_stress=[167.,194.1])
    point = MaterialPointInput(old,trial,1.,.1,np.empty(0),state,state_schema=law.state_schema)
    result = reduce_surface_material(law,point,relative_tolerance=1.e-13)
    assert np.linalg.norm(result.first_piola[:,2]) < 6.25e-8
    np.testing.assert_array_equal(result.deformation_gradient[:,:2],old[:,:2])


@pytest.mark.parametrize("interface", ["linear", "exponential"])
@pytest.mark.parametrize("local_search", [False, True])
def test_assembled_holder_follows_moving_supported_blank(interface,local_search,monkeypatch):
    import weakref
    from dolfinx.fem import petsc as fp
    from dolfinx import fem
    from mpi4py import MPI
    import ufl
    from test_linear_shell_foundation import roof
    from agentfem.operators._plastic_shell import FlatPlasticShellAssembly
    from agentfem.constitutive._hill48 import HillPointMaterial
    domain,W,v,_ = roof(1,flat=True,comm=MPI.COMM_WORLD)
    domain.geometry.x[:,0] *= 50.
    domain.geometry.x[:,1] *= 5.
    area = 250.  # verification footprint in mm², not an assumed active die area
    q = fem.Function(W)
    law = HillPointMaterial(young=206000.,poisson=.3,ratios=[1.,1.0402,1.24897,1.07895,1.,1.],
        plastic_strain=[0.,.01,.02],yield_stress=[167.,194.1,219.13])
    shell = FlatPlasticShellAssembly(q,law,thickness=.78,layers=5)
    # Free vertical nodal motion; suppress rigid in-plane and rotational modes.
    keep = [W.sub(0).sub(axis).collapse()[1] for axis in (0,1)] + [W.sub(1).collapse()[1]]
    bc = fem.dirichletbc(fem.Function(W),np.unique(np.concatenate([np.asarray(a).ravel() for a in keep])).astype(np.int32))
    travel,base = (fem.Constant(domain,0.) for _ in range(2))
    z = shell.face_position(signed_offset=.39)[2]-.39
    mid = ufl.split(q)[0][2]
    k, support = 20000.,5000.
    overlap = ufl.max_value(z+travel,0.)
    measure = ufl.Measure("dx",domain=domain,metadata={"quadrature_degree":4})
    if interface == "linear":
        pressure = k*overlap
        indentation = 175./(area*k)
    else:
        from agentfem.boundary_models._soft_pressure import exponential_pressure
        from scipy.optimize import brentq
        pressure = exponential_pressure(-z-travel,clearance=.39,pressure_at_touch=5.)
        x = brentq(lambda x: x*np.expm1(x)-175./area*np.expm1(1)/5.,0.,1.)
        indentation = .39*(x-1)
    work = -(pressure*ufl.derivative(z,q,v) + support*(mid-base)*ufl.split(v)[0][2])*measure
    opts = dict(snes_atol=1e-9,snes_rtol=1e-10,ksp_type="preonly",pc_type="lu",
                pc_factor_mat_solver_type="mumps")
    control = dict(external_work=work,bcs=[bc],travel=travel,reaction=fem.form(pressure*measure),
                   target=175.,force_atol=1e-7,dt=1.,options=opts,local_search=local_search)
    owners = []
    create = fp.NonlinearProblem
    def tracked(*args,**kwargs):
        problem = create(*args,**kwargs)
        owners.append(weakref.ref(problem))
        return problem
    monkeypatch.setattr(fp,"NonlinearProblem",tracked)
    for station,b in enumerate((0.,-.01),1):
        base.value = b
        h = shell.solve_force_controlled_increment(**control,bracket=(-.45,.08),time=float(station))
        np.testing.assert_allclose(h,indentation+175./(area*support)-b,atol=1e-10)
    accepted = q.x.array.copy()
    layers = shell.section.snapshot()
    with pytest.raises(ValueError,match="different signs"):
        shell.solve_force_controlled_increment(**control,bracket=(.09,.1),time=3.)
    np.testing.assert_array_equal(q.x.array,accepted)
    for name,value in shell.section.snapshot().items():
        np.testing.assert_array_equal(value,layers[name])
    assert shell.accepted_time == 2. and float(travel.value) == h
    assert owners and all(ref() is None for ref in owners)
    if local_search and domain.comm.size == 1:
        from agentfem.operators._coupled_shell_tool import coupled_tool_increment
        base.value = -.01001
        joint = dict(travel=travel,reaction=pressure*measure,target=175.,
            predictor=h,force_atol=1e-7,sheet_atol=1e-8,time=3.,dt=1.,max_iterations=20)
        from agentfem.diagnostics import ComputationalFailure
        with pytest.raises(ComputationalFailure) as failure:
            coupled_tool_increment(shell,work,[bc],bracket=(h-1e-10,h+1e-10),**joint)
        assert failure.value.as_dict()["code"] == "AF-TOOL-LINE-SEARCH"
        binding = shell._tool_form_binding
        assert float(travel.value) == h and shell.accepted_time == 2.
        np.testing.assert_array_equal(q.x.array,accepted)
        for key,value in shell.section.snapshot().items():
            np.testing.assert_array_equal(value,layers[key])
        coupled = dict(travel=travel, reaction=joint["reaction"], target=175.,
                       force_atol=1e-7, dt=1., options={**opts, "snes_atol":1e-8})
        shell.solve_coupled_tool_increment(work,[bc],bracket=(h-.01,h+.01),
                                           time=3.,predicted_travel=h,**coupled)
        assert shell._tool_form_binding is binding
        from agentfem.operators._coupled_shell_tool import _tool_forms
        assert _tool_forms(shell, work, travel, 2*pressure*measure) is not binding[1]
        np.testing.assert_allclose(float(travel.value),indentation+175./(area*support)+.01001,
                                   rtol=0.,atol=1e-10)
        # Force the joint iteration budget to zero progress by rejecting at
        # the public boundary. The fallback must solve the *new* base motion,
        # using the same target, not publish the previous accepted position.
        from agentfem.operators import _coupled_shell_tool
        def reject(*args,**kwargs):
            raise ComputationalFailure({"code":"AF-TOOL-ITERATION-LIMIT","suggestions":[]}, "injected rejection")
        monkeypatch.setattr(_coupled_shell_tool,"coupled_tool_increment",reject)
        base.value = -.01002
        timers = {}
        assert shell.solve_coupled_tool_increment(work,[bc],bracket=(h-.01,h+.01),
            time=4.,timers=timers,**coupled) == (None,None)
        assert timers["fallback_reason"] == "AF-TOOL-ITERATION-LIMIT"
        assert shell.accepted_time == 4.
        np.testing.assert_allclose(float(travel.value),indentation+175./(area*support)+.01002,
                                   rtol=0.,atol=1e-10)


def test_frozen_standard_deck_midsurface_gap_has_no_artificial_preload():
    """Rigid, undeformed blank: a geometry check before applying holder force."""
    from agentfem.boundary_models._rounded_corner import rounded_corner_gap
    from agentfem.boundary_models._soft_pressure import exponential_pressure
    # mm, MPa: shared flat footprint of holder and die. Positive clearance
    # is measured from the shell reference location in this specific route.
    blank = [[55.,0.]]
    for center,axes in (([81.,5.39],[[1.,0.],[0.,-1.]]),
                        ([31.,-5.39],[[-1.,0.],[0.,1.]])):
        gap,_ = rounded_corner_gap(blank,center=center,outward_axes=axes,radius=5.)
        np.testing.assert_allclose(gap,.39,atol=1e-14)
        p = float(exponential_pressure(float(gap[0]),clearance=.39,pressure_at_touch=5.))
        assert abs(p) < 1e-12
    # Using a physical face offset here would instead apply 5 MPa before
    # any tool motion: 1250 N over the flat 50 x 5 mm footprint alone.
    assert float(exponential_pressure(0.,clearance=.39,pressure_at_touch=5.))*250 == pytest.approx(1250.)


def test_holder_footprint_ends_and_outer_corner():
    import ufl
    from agentfem.boundary_models._rounded_corner import rounded_corner_gap_form
    # At first touch one must not integrate pressure on the flat extension
    # left of x=31. Check the sharp lip, outer arc and both straight faces.
    for x,z,expected in [(0.,0.,np.hypot(31.,.39)),(30.7,-.01,.5),
                         (31.,0.,.39),(55.,0.,.39),(30.,2.,1.),
                         (81.,0.,.39),(84.,1.39,0.),(86.2,6.,.2)]:
        gap = rounded_corner_gap_form(ufl.as_ufl(x-81.),ufl.as_ufl(5.39-z),5.,
                                      first_axis_backstop=50.)
        assert float(gap) == pytest.approx(expected,abs=1e-12)
