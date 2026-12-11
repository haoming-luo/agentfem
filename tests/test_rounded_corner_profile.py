"""An analytical profile is a rigid geometry asset, not a forming-case model."""
import numpy as np
import pytest
import ufl

from agentfem.boundary_models import RoundedCorner, prescribed_rigid_motion, rigid_body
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
