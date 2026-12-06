"""NUMISHEET '93, mild steel: component checks before any flange-angle comparison."""
import numpy as np
import pytest

from agentfem.boundary_models import frictionless_penalty_contact_law, rigid_cylinder, rigid_plane
from agentfem.constitutive._hill48 import Hill48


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
