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


def test_moment_release_of_restrained_circular_seam(record_property):
    """Two coincident lips held shut, then released under opposite couples."""
    from basix.ufl import element,mixed_element
    from dolfinx.fem.petsc import LinearProblem
    from agentfem import mesh as afmesh
    from agentfem.operators._linear_shell import linear_shell_operator
    comm = MPI.COMM_WORLD
    n,R,t,E,M = 96,20.,.5,100000.,.01
    ang = np.arange(n+1)*2*np.pi/n
    # Bit-identical seam coordinates, separate connectivity.
    yz = np.column_stack((R*np.sin(ang),R*np.cos(ang)))
    yz[-1] = yz[0]
    xyz = np.vstack([np.column_stack((np.full(n+1,x),yz)) for x in (0.,.5,1.)])
    cells = []
    for i in range(2):
        for j in range(n):
            a=i*(n+1)+j
            cells.extend(((a,a+n+1,a+1),(a+1,a+n+1,a+n+2)))
    cells = np.array(cells,dtype=np.int64)
    domain = afmesh.from_arrays(cells=cells if not comm.rank else cells[:0],
        coordinates=xyz if not comm.rank else xyz[:0],
        coordinate_element=ufl.Mesh(element("Lagrange","triangle",1,shape=(3,))),comm=comm)
    W = fem.functionspace(domain,mixed_element([element("P","triangle",2,shape=(3,)),
                                                element("CR","triangle",1,shape=(3,))]))
    q,v = ufl.TrialFunction(W),ufl.TestFunction(W)
    op = linear_shell_operator(q,v,young=E,poisson=0.,thickness=t)
    seam = mesh.locate_entities_boundary(domain,1,lambda x:np.isclose(x[2],R))
    domain.topology.create_connectivity(1,2)
    adjacent = domain.topology.connectivity(1,2)
    parents = np.array([adjacent.links(f)[0] for f in seam],dtype=np.int32)
    sides = np.where(mesh.compute_midpoints(domain,2,parents)[:,1]>0,1,2).astype(np.int32)
    order = np.argsort(seam)
    tags = mesh.meshtags(domain,1,seam[order],sides[order])
    ds = ufl.Measure("ds",domain=domain,subdomain_data=tags)
    moment = ufl.split(v)[1][0]
    work = M*moment*ds(1)-M*moment*ds(2)
    opposite = mesh.locate_entities(domain,1,lambda x:np.isclose(x[2],-R))
    zero = fem.Function(W)
    def clamp(edges):
        return fem.dirichletbc(zero,fem.locate_dofs_topological(W,1,edges))
    gaps = []
    for held in (True,False):
        problem = LinearProblem(op.expression,work,bcs=[clamp(opposite)]+([clamp(seam)] if held else []),
            petsc_options_prefix="seam_release_",petsc_options={"ksp_type":"preonly",
            "pc_type":"lu","pc_factor_mat_solver_type":"mumps"})
        u = problem.solve()
        assert problem.solver.getConvergedReason()>0
        y = ufl.split(u)[0][1]
        gaps.append(comm.allreduce(fem.assemble_scalar(fem.form(y*ds(1)-y*ds(2))),op=MPI.SUM))
    expected = 2*np.pi*R**2*M/(E*t**3/12)
    record_property("closed_open_beam_reference_mm",[gaps[0],gaps[1],expected])
    assert abs(gaps[0]) < 1e-12
    # Positive X couple at the +Y half moves its lip toward negative Y.
    assert gaps[1] == pytest.approx(-expected,rel=.02)
