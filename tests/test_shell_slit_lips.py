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

    # BM3 specifies a straight chord at mid-height, not averaged over the
    # ring width. Probe distinct material coordinates, even though X0 is
    # identical on both lips. A quadratic lip separates the two observables.
    from agentfem import results
    q.sub(0).interpolate(lambda s:np.array([0*s[0],s[0]*(.02+.04*s[1]**2),0*s[0]]))
    q.x.scatter_forward()
    displacement = q.sub(0).collapse()
    left = results.probe(displacement,at=(0.,.5,0.))
    right = results.probe(displacement,at=(1.,.5,0.))
    chord = np.linalg.norm(np.asarray(right)-left)
    averaged = np.linalg.norm(np.diff(centers(),axis=0))
    assert chord == pytest.approx(.03,abs=1e-12)
    assert averaged == pytest.approx(.02+.04/3,abs=1e-12)
    assert abs(averaged/chord-1) > .1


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
    gaps, energies = [], []
    for held in (True,False):
        problem = LinearProblem(op.expression,work,bcs=[clamp(opposite)]+([clamp(seam)] if held else []),
            petsc_options_prefix="seam_release_",petsc_options={"ksp_type":"preonly",
            "pc_type":"lu","pc_factor_mat_solver_type":"mumps"})
        u = problem.solve()
        assert problem.solver.getConvergedReason()>0
        y = ufl.split(u)[0][1]
        gaps.append(comm.allreduce(fem.assemble_scalar(fem.form(y*ds(1)-y*ds(2))),op=MPI.SUM))
        # Opposite end couples bend the unit-width ring at constant moment.
        # For proportional loading, work is half the final moment times
        # the relative end rotation; compute internal energy independently.
        def integral(form):
            return comm.allreduce(fem.assemble_scalar(fem.form(form)), op=MPI.SUM)
        energy = .5*integral(ufl.action(ufl.action(op.expression,u),u))
        assert energy == pytest.approx(.5*integral(ufl.action(work,u)),rel=1e-7,abs=1e-12)
        energies.append(energy)
    expected = 2*np.pi*R**2*M/(E*t**3/12)
    record_property("closed_open_beam_reference_mm",[gaps[0],gaps[1],expected])
    assert abs(gaps[0]) < 1e-12
    # Positive X couple at the +Y half moves its lip toward negative Y.
    assert gaps[1] == pytest.approx(-expected,rel=.02)
    energy_reference = (2*np.pi*R)*M**2/(2*(E*t**3/12))
    record_property("closed_open_energy_reference",[energies[0],energies[1],energy_reference])
    assert abs(energies[0]) < 1e-12
    assert energies[1] == pytest.approx(energy_reference,rel=.02)
    if comm.size == 1:
        # Release relative constraints, not grounded seam supports. Translate
        # the opposite support: the closed lips must follow it without a gap.
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve
        from agentfem.constraints.affine import _build_reduction
        matrix = fem.assemble_matrix(fem.form(op.expression))
        K = matrix.to_scipy().tocsr()
        b = fem.assemble_vector(fem.form(work)).array.copy()
        translation = fem.Function(W)
        translation.sub(0).interpolate(lambda x:np.broadcast_to([[0.],[.1],[0.]],x.shape))
        fixed = fem.locate_dofs_topological(W,1,opposite)
        anchor = {int(i):translation.x.array[i] for i in fixed}
        pairs = _seam_pairs(W,[seam[sides==1],seam[sides==2]],0)
        def solve_shift(relations,prescribed,rhs):
            red = _build_reduction(len(b),relations,prescribed)
            T = csr_matrix((red.coefficients,red.column_indices,red.row_offsets),
                           shape=(red.full_size,red.reduced_size))
            values = spsolve((T.T@K@T).tocsc(),T.T@(rhs-K@red.offset))
            return red.reconstruct(values)
        closed = solve_shift(pairs,anchor,b)
        np.testing.assert_allclose(closed,translation.x.array,atol=2e-8)
        reaction = K@closed-b
        assert np.linalg.norm(reaction[list(pairs)]) > M*.1
        increment = solve_shift({},dict.fromkeys(anchor,0.),-reaction)
        # Compare every displacement and rotation with the direct PETSc
        # open-seam solve (which used zero support translation).
        np.testing.assert_allclose(closed+increment-translation.x.array,u.x.array,atol=2e-8)


def _seam_pairs(W,edges,axial_coordinate):
    pairs = {}
    for part in (0,1):
        for axis in range(3):
            space, parent = W.sub(part).sub(axis).collapse()
            coordinates = space.tabulate_dof_coordinates()
            def ordered(facets, space=space, coordinates=coordinates, parent=parent):
                ids = fem.locate_dofs_topological(space,1,facets)
                ids = ids[np.argsort(coordinates[ids,axial_coordinate])]
                return coordinates[ids,axial_coordinate], np.asarray(parent).ravel()[ids]
            lx,left = ordered(edges[0])
            rx,right = ordered(edges[1])
            np.testing.assert_allclose(lx,rx,atol=1e-13)
            pairs.update({int(r):{int(l):1.} for l,r in zip(left,right,strict=True)})
    return pairs


def test_seam_tie_preserves_rigid_motion_and_cancels_opposed_moments():
    """Equality of lips is not a support: use the existing serial reduction."""
    from scipy.spatial.transform import Rotation
    from agentfem.constraints.affine import _build_reduction
    domain,W,v,_ = roof(3,flat=True,comm=MPI.COMM_SELF)
    edges = [mesh.locate_entities_boundary(domain,1,lambda x,k=k:np.isclose(x[0],k))
             for k in (0,1)]
    pairs = _seam_pairs(W,edges,1)
    q = fem.Function(W)
    t = _build_reduction(len(q.x.array),pairs,{})
    rv = np.array([.2,-.3,.17])
    Q = Rotation.from_rotvec(rv).as_matrix()
    def move(s):
        X = np.vstack((np.cos(2*np.pi*s[0]),np.sin(2*np.pi*s[0]),s[1]))
        return (Q-np.eye(3))@X+np.array([[.3],[.2],[-.1]])
    q.sub(0).interpolate(move)
    q.sub(1).interpolate(lambda s:np.broadcast_to(rv[:,None],s.shape))
    np.testing.assert_allclose(t.reconstruct(q.x.array[t.independent_full_dofs]),q.x.array,atol=1e-13)
    assert np.linalg.norm(q.x.array[list(pairs)]) > 1
    ids = np.concatenate(edges)
    order = np.argsort(ids)
    tags = mesh.meshtags(domain,1,ids[order],np.repeat([1,2],[len(e) for e in edges]).astype(np.int32)[order])
    ds = ufl.Measure("ds",domain=domain,subdomain_data=tags)
    m = ufl.split(v)[1][0]
    load = fem.assemble_vector(fem.form(m*ds(1)-m*ds(2))).array
    from scipy.sparse import csr_matrix
    T = csr_matrix((t.coefficients,t.column_indices,t.row_offsets),shape=(t.full_size,t.reduced_size))
    assert np.linalg.norm(load) > .1
    assert np.linalg.norm(T.T@load) < 1e-13
