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


def test_retained_history_large_transverse_offset():
    # All points share a large X coordinate; their identity differs along Y.
    src = np.array([[[1e12, .001], [1e12, .002]]])
    dst = src[:, ::-1].copy()
    np.testing.assert_array_equal(retained_point_indices([0], src, dst), [1, 0])
    dst[0, 0, 1] += .0001
    with pytest.raises(ValueError, match="one-to-one"):
        retained_point_indices([0], src, dst)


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


def test_curved_submesh_stages_only_accepted_history():
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI
    from agentfem.constitutive.finite_strain_plasticity import FiniteStrainJ2Logarithmic
    from agentfem.operators._plastic_shell import PlasticShellAssembly
    from test_linear_shell_foundation import roof
    parent,W,_,_ = roof(4,flat=True,comm=MPI.COMM_WORLD)
    keep = mesh.locate_entities(parent,2,lambda x:x[0] <= .5+1e-12)
    child, mapping, _, _ = mesh.create_submesh(parent,2,keep)
    V = fem.functionspace(child,W.ufl_element())
    def shell(domain, space, *, shift=0.,layers=3):
        x = ufl.SpatialCoordinate(domain)
        X = ufl.as_vector((x[0],x[1],.2*x[0]*x[1]+shift))
        law = FiniteStrainJ2Logarithmic(young=2000.,poisson=.3,yield_stress=10.,hardening_modulus=100.)
        return PlasticShellAssembly(fem.Function(space),law,thickness=.1,layers=layers,reference_surface=X)
    def load(run,scale):
        run.state.sub(0).interpolate(lambda x:scale*np.array([.04*x[0]**2,.03*x[1],.01*x[0]*x[1]]))
        run.state.sub(1).interpolate(lambda x:scale*np.array([.03*x[1],.05*x[0],.02*x[1]]))
        run.state.x.scatter_forward()
        run.refresh(time=1.,dt=1.)
    p, c, independent = shell(parent,W),shell(child,V),shell(child,V)
    for run in (p,independent):
        load(run,1.)
        run._accept_current(1.)
    from agentfem.constitutive._submesh_points import retained_shell_dofs
    dofs = retained_shell_dofs(W,V,mapping)
    np.testing.assert_allclose(p.state.x.array[dofs],independent.state.x.array,atol=2e-15)
    # Even coincident edge midpoint translation and CR rotation retain
    # distinct identities. No merging by coordinate.
    assert np.unique(dofs).size == dofs.size
    load(p,1.3)  # unaccepted probe must not leak into the extracted cells
    snapshot = c.retained_section_snapshot(p,mapping)
    for name,expected in independent.section.snapshot().items():
        np.testing.assert_allclose(snapshot[name],expected,rtol=1e-10,atol=1e-9)
    assert not np.any(c.section.layers[0].committed["equivalent_plastic_strain"].values)
    for wrong in (shell(child,V,shift=1.),shell(child,V,layers=5)):
        with pytest.raises(ValueError,match="matching"):
            wrong.inherit_retained_state(p,mapping)
        assert wrong.accepted_time == 0. and not np.any(wrong.state.x.array)
    c.inherit_retained_state(p,mapping)
    assert c.accepted_time == 1.
    np.testing.assert_allclose(c.state.x.array,independent.state.x.array,atol=2e-15)
    with pytest.raises(ValueError,match="fresh child"):
        c.inherit_retained_state(p,mapping)
    for run in (c,independent):
        run.state.x.array[:] *= .9
        run.state.x.scatter_forward()
        run.refresh(time=2.,dt=1.)
        run._accept_current(2.)
    unloaded = c.section.snapshot()
    for name,expected in independent.section.snapshot().items():
        np.testing.assert_allclose(unloaded[name],expected,rtol=1e-10,atol=1e-9)

    # Remove all imposed deformation except a support at x=0. Keep that
    # edge at its accepted position; the freshly cut edge at x=.5 is free.
    left = mesh.locate_entities_boundary(child,1,lambda x:np.isclose(x[0],0.))
    locked = fem.locate_dofs_topological(V,1,left)
    v = ufl.TestFunction(V)
    no_load = fem.Constant(child,0.)*ufl.split(v)[0][0]*ufl.dx
    before = c.state.x.array.copy()
    for run in (c,independent):
        anchor = run.state.copy()
        bc = fem.dirichletbc(anchor,locked)
        run.solve_increment(no_load,[bc],time=3.,dt=1.,options={
            "snes_rtol":1e-9,"snes_atol":1e-10,"snes_max_it":40,
            "ksp_type":"preonly","pc_type":"lu","pc_factor_mat_solver_type":"mumps"})
    change = np.max(np.abs(c.state.x.array-before),initial=0.)
    assert child.comm.allreduce(change,op=MPI.MAX) > 1e-4
    np.testing.assert_allclose(c.state.x.array,independent.state.x.array,rtol=1e-8,atol=1e-9)
    after = c.section.snapshot()
    for name,expected in independent.section.snapshot().items():
        np.testing.assert_allclose(after[name],expected,rtol=1e-8,atol=1e-8)
