import numpy as np
import pytest

from agentfem.constitutive._submesh_points import retained_point_indices


def test_retained_point_order_and_layers():
    # Two coincident cells can have completely different material history.
    xyz = np.tile([[[0.,0.], [.4,.2], [.2,.4]]],(3,1,1))
    ids = np.array([2,0])
    order = [2,0,1]
    child = xyz[ids][:,order]
    indices = retained_point_indices(ids,xyz,child)
    history = np.arange(3*3*5*6).reshape(3,3,5,6)
    np.testing.assert_array_equal(history.reshape(-1,5,6)[indices],
                                  history[ids][:,order].reshape(-1,5,6))
    with pytest.raises(ValueError,match="distinct"):
        retained_point_indices([0,0],xyz,child)
    with pytest.raises(ValueError,match="one-to-one"):
        retained_point_indices(ids,xyz,child[:,[0,0,2]])
    with pytest.raises(ValueError,match="one-to-one"):
        retained_point_indices(ids,xyz,child+.00001)


def test_real_retained_submesh():
    import basix
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI
    parent = mesh.create_unit_square(MPI.COMM_WORLD,5,4)
    dim = parent.topology.dim
    keep = mesh.locate_entities(parent,dim,lambda x:x[1] <= .5+1e-12)
    child, mapping, _, _ = mesh.create_submesh(parent,dim,keep)
    def coords(domain):
        im = domain.topology.index_map(dim)
        rows = np.arange(im.size_local+im.num_ghosts,dtype=np.int32)
        pts,_ = basix.make_quadrature(domain.basix_cell(),2)
        return rows,fem.Expression(ufl.SpatialCoordinate(domain),pts).eval(domain,rows)
    _,src = coords(parent)
    rows,dst = coords(child)
    ids = mapping.sub_topology_to_topology(rows,False)
    gather = retained_point_indices(ids,src,dst)
    np.testing.assert_allclose(src.reshape(-1,2)[gather],dst.reshape(-1,2),atol=1e-14)
    assert child.topology.index_map(dim).size_global == 20
