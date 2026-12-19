# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical rigid-tool distances, contact linearisations and branch limits."""
import numpy as np
import pytest
from agentfem import boundary_models as bm


def tool(**kwargs):
    return bm.RoundedPrism(**dict(dict(center=(0,0,0), size=(70,60), corner_radius=10.,
                                    edge_radius=5., normal_z=1), **kwargs))


@pytest.mark.parametrize("aperture", [False,True])
def test_flat_wall_rolled_edges_and_corner(aperture):
    s=tool(aperture=aperture)
    sign = -1 if aperture else 1
    # Sweep out from the centre of a plan-view corner. Include negative coordinates.
    radial=np.array([-.6,.8,0.])
    centre=np.array([-25.,20.,0.])
    z=np.array([0.,0.,1.])
    n=sign*.8*radial+.6*z
    corner=centre+(10-sign*5)*radial-5*z
    p=np.array([[50 if aperture else 0,0,.4], [35-.2*sign,0,-10],
                corner+4.9*n, [35-5*sign+sign*4.08,5,-5+3.06]])
    q=s.project(p)
    np.testing.assert_allclose(q.signed_gaps,[.4,-.2,-.1,.1],atol=1.e-12)
    np.testing.assert_allclose(q.normals,[z,[sign,0,0],n,[sign*.8,0,.6]],atol=1.e-12)
    H=s.gap_differential(q).hessian
    for axis in np.eye(3):
        eps=1.e-5
        a,b=s.project(p+axis*eps),s.project(p-axis*eps)
        np.testing.assert_allclose((a.signed_gaps-b.signed_gaps)/(2*eps),q.normals@axis,atol=1e-8)
        np.testing.assert_allclose((a.normals-b.normals)/(2*eps),H@axis,atol=1e-8)
    assert not s.project(p,maximum_distance=.05).all_valid
    with pytest.raises(ValueError):
        tool(normal_z=-1).gap_differential(q)


def test_medial_axis_and_geometry_validation():
    assert not tool(aperture=True).project([[0.,0.,0.]]).all_valid
    assert not tool().project([[30.,0.,-5.]]).all_valid
    for args in [dict(edge_radius=10),dict(normal_z=0),dict(size=(-1.,5.)),dict(corner_radius=np.nan)]:
        with pytest.raises(ValueError):
            tool(**args)


def test_sharp_aperture_has_no_artificial_fillet():
    s = tool(edge_radius=0., aperture=True)
    p = s.project([[34.7,0.,.4], [35.1,0.,-.2], [34.,0.,-.1]])
    np.testing.assert_allclose(p.signed_gaps, [.5,-.1,1.], atol=1.e-12)
    np.testing.assert_allclose(p.normals, [[-.6,0.,.8],[-1.,0.,0.],[-1.,0.,0.]], atol=1.e-12)
    assert not s.project([[35.,0.,0.]]).all_valid
    with pytest.raises(ValueError):
        tool(edge_radius=-1.)
