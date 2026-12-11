"""An analytical profile is a rigid geometry asset, not a forming-case model."""
import numpy as np
import pytest
import ufl

from agentfem.boundary_models import RoundedCorner, prescribed_rigid_motion, rigid_body, rigid_plane
from agentfem.boundary_models._rounded_corner import profile_gap_form


def test_clipped_fillet_signed_gaps_face_arc_back_and_sharp_corner():
    profile = RoundedCorner((0.,0.),((1,0),(0,1)),2.,backstop=4.)
    points = np.array([[3.,-1.],[-1.,3.],[2.,2.],[-5.,0.],[-5.,3.],[-1.,1.5]])
    projection = profile.project(points)
    expected = [1.,1.,np.sqrt(8.)-2.,1.,np.sqrt(2.),-.5]
    np.testing.assert_allclose(projection.signed_gaps,expected)
    np.testing.assert_allclose(points-projection.signed_gaps[:,None]*projection.normals,
                               projection.closest_points)
    for point,gap in zip(points,expected):
        assert float(profile_gap_form(profile,tuple(map(ufl.as_ufl,point)))) == pytest.approx(gap)
    assert not profile.project((-4.,2.)).all_valid
    assert not profile.project((-1.,-1.)).all_valid
    assert not profile.project((4.,0.),maximum_distance=.1).all_valid


def test_rigid_motion_rotates_surface_and_normals():
    profile = RoundedCorner((2.,3.),((1,0),(0,1)),1.)
    assert rigid_body(profile).dimension == 2
    motion = prescribed_rigid_motion(translation=(2.,-1.),rotation=np.pi/2,
                                     reference_point=(2.,3.))
    projected = profile.project((4.,4.),motion=motion,factor=1.)
    np.testing.assert_allclose(projected.signed_gaps,[1.])
    np.testing.assert_allclose(projected.normals,[[0.,1.]],atol=1e-12)


@pytest.mark.parametrize("surface", [
    rigid_plane(point=(2.,-1.),normal=(.6,.8)),
    RoundedCorner((3.,-2.),((.6,.8),(-.8,.6)),1.5),
    rigid_plane(point=(1.,-2.,3.),normal=(0.,.6,.8)),
])
def test_translated_gap_and_virtual_normal_match_exact_point_projection(surface):
    from ufl.algorithms import expand_derivatives

    dim = surface.dimension
    dx = (.5, -.125, .2)[:dim]
    x = (5., 3., 8.)[:dim]
    point = ufl.variable(ufl.as_vector(x))
    gap = surface.signed_gap_form(point, translation=dx)
    normal = expand_derivatives(ufl.diff(gap,point))
    exact = surface.project(x,motion=prescribed_rigid_motion(translation=dx),factor=1.)
    assert float(gap) == pytest.approx(exact.signed_gaps[0])
    np.testing.assert_allclose([float(normal[j]) for j in range(dim)],exact.normals[0],atol=1e-12)


@pytest.mark.parametrize("axes",[(0,2),(2,1),(1,0)])
def test_extruded_plane_has_no_force_or_slip_along_extrusion(axes):
    from ufl.algorithms import expand_derivatives
    from agentfem.boundary_models._profile_contact import translated_profile_frame
    surface = rigid_plane(point=(1.,2.),normal=(.6,.8))
    p = np.array([3.,4.,5.])
    frame = translated_profile_frame(surface,ufl.as_vector(p),axes=axes,translation=(.1,.2))
    basis = np.eye(3)[list(axes)]
    assert float(frame.gap) == pytest.approx((p[list(axes)]-[1.1,2.2])@surface.normal)
    for expr,values in ((frame.normal,[.6,.8]),(frame.tangent,[.8,-.6])):
        field = expand_derivatives(expr)
        np.testing.assert_allclose([float(field[j]) for j in range(3)], values@basis, atol=1e-12)
