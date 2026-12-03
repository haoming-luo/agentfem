"""Two independent traces at the seam of an already-slit cylindrical chart."""
import numpy as np
import pytest
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
from agentfem.operators._plastic_shell import PlasticShellAssembly
from test_linear_shell_foundation import roof


def test_coincident_cylindrical_lips_move_independently():
    domain,W,_,_ = roof(4,flat=True,comm=MPI.COMM_WORLD)
    x = ufl.SpatialCoordinate(domain)
    angle = 2*np.pi*x[0]
    X = ufl.as_vector((ufl.cos(angle),ufl.sin(angle),x[1]))
    q = fem.Function(W)
    shell = PlasticShellAssembly(q,FiniteStrainJ2Logarithmic(young=2000.,poisson=.3,
        yield_stress=10.,hardening_modulus=100.),thickness=.1,layers=3,reference_surface=X)
    edges = [mesh.locate_entities_boundary(domain,1,lambda s,k=k:np.isclose(s[0],k))
             for k in (0,1)]
    indices = np.concatenate(edges)
    order = np.argsort(indices)
    tags = mesh.meshtags(domain,1,indices[order],np.repeat([1,2],[len(e) for e in edges]).astype(np.int32)[order])
    ds = ufl.Measure("ds",domain=domain,subdomain_data=tags)
    # Both axial edges are unit length physically and in the parameter chart.
    def integral(form):
        return domain.comm.allreduce(fem.assemble_scalar(fem.form(form)),op=MPI.SUM)
    for side in (1,2):
        assert integral(1*ds(side)) == pytest.approx(1.)
    for part in (0,1):
        left,right = [fem.locate_dofs_topological(W.sub(part),1,e) for e in edges]
        assert not np.intersect1d(left,right).size
    lip = shell.face_position(signed_offset=0.)
    def centers():
        return np.array([[integral(lip[i]*ds(side)) for i in range(3)] for side in (1,2)])
    reference = centers()
    np.testing.assert_allclose(reference,[[1,0,.5],[1,0,.5]],atol=1e-12)
    q.sub(0).interpolate(lambda s:np.array([0*s[0],.02*s[0],0*s[0]]))
    q.x.scatter_forward()
    moved = centers()
    np.testing.assert_allclose(moved-reference,[[0,0,0],[0,.02,0]],atol=1e-12)
    assert np.linalg.norm(moved[1]-moved[0]) == pytest.approx(.02)
