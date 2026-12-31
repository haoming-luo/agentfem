"""Physical invariants for general mapped meshes, independent of benchmark fixtures."""
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import mesh, results


@pytest.mark.parametrize("kind,dim", [
    ("triangle", 2), ("quadrilateral", 2), ("tetrahedron", 3), ("hexahedron", 3),
])
def test_structured_bias_preserves_native_topology_and_volume(kind, dim):
    grid = mesh.rectangle if dim == 2 else mesh.cuboid
    lo, hi, count = (-2., 1., 0.)[:dim], (8., 4., 1.)[:dim], (8, 3, 2)[:dim]
    spacing = {"x": (.1, 1.), "y": (.5, .25)}
    logical = grid((0., 0., 0.)[:dim], (8., 3., 1.)[:dim], count, cell_type=kind)
    real = grid(lo, hi, count, cell_type=kind, end_spacing=spacing)
    for i, pair in enumerate(spacing.values()):
        expected = mesh.geometric_axis(lo[i], hi[i], count[i], spacing=pair)
        local = np.rint(logical.geometry.x[:, i]).astype(int)
        np.testing.assert_array_equal(real.geometry.x[:, i], expected[local])
    np.testing.assert_array_equal(logical.geometry.dofmaps[0], real.geometry.dofmaps[0])
    assert results.integral(1., measure=mesh.cell_measure(real)) == pytest.approx(30.)


@pytest.mark.parametrize("bad", [{"z": (1., 2.)}, (1., 2.), {"y": (-1., 2.)}, {"x": (.1,)}])
def test_bad_spacing_raises_on_every_rank(bad):
    with pytest.raises(ValueError, match="end_spacing"):
        mesh.rectangle((0., 0.), (2., 1.), (8, 3), end_spacing=bad)


@pytest.mark.skipif(MPI.COMM_WORLD.size < 2, reason="requires MPI")
def test_axis_grading_must_agree_before_partitioning():
    spacing = {"x": (.1, .5)} if MPI.COMM_WORLD.rank else None
    with pytest.raises(ValueError, match="same structured grid"):
        mesh.rectangle((0., 0.), (2., 1.), (8, 3), end_spacing=spacing)


@pytest.mark.parametrize("first,last", [(1., 1.), (.1, 1.), (1., .1), (1., 1. + 1.e-10)])
def test_geometric_axis_ratio_and_endpoints(first, last):
    x = mesh.geometric_axis(-2., 8., 26, spacing=(first, last))
    assert (x[0], x[-1], len(x)) == (-2., 8., 27)
    h = np.diff(x)
    assert np.all(h > 0)
    q = np.sqrt(h[1:] / h[:-1])
    np.testing.assert_allclose(q - 1 / q, (last - first) / 10, atol=1.e-13)
    mirror = mesh.geometric_axis(-2., 8., 26, spacing=(last, first))
    np.testing.assert_allclose(mirror[::-1], 6. - x, atol=1.e-13)


@pytest.mark.parametrize("n,spacing", [(0, (1., 2.)), (True, (1., 2.)), (2, (0., 1.)),
                                       (3, (1., np.inf)), (100, (1., 1.e16))])
def test_invalid_geometric_axis(n, spacing):
    with pytest.raises(ValueError):
        mesh.geometric_axis(0., 1., n, spacing=spacing)


@pytest.mark.parametrize("kind", ["triangle", "quadrilateral", "hexahedron"])
@pytest.mark.parametrize("periodic", [0, 1, 2])
def test_single_periodic_axis_has_no_free_seam(kind, periodic):
    # One full turn of an eight-sided polygon, two physical end planes.
    from dolfinx.mesh import exterior_facet_indices
    solid = kind == "hexahedron"
    if periodic == 2 and not solid:
        with pytest.raises(ValueError, match="periodic_axis"):
            mesh.mapped_grid(axes=([0,1],)*2, cell_type=kind, periodic_axis=2, comm=MPI.COMM_SELF)
        return
    axes = [[0., 2., 3.]]
    if solid:
        axes.append([1., 2.])
    axes.insert(periodic, np.linspace(0., 2*np.pi, 9))
    def mapped(p):
        a = p[periodic]
        axial, *radial = np.delete(p, periodic, axis=0)
        r = radial[0] if solid else 2.
        return np.vstack((r*np.cos(a), r*np.sin(a), axial))
    d = mesh.mapped_grid(axes=axes, mapping=mapped, cell_type=kind,
                         periodic_axis=periodic, comm=MPI.COMM_SELF)
    dim = d.topology.dim
    assert d.topology.index_map(0).size_global == 8*3*(2 if solid else 1)
    d.topology.create_connectivity(dim-1,dim)
    assert len(exterior_facet_indices(d.topology)) == (48 if solid else 16)
    area = 8*.5*3*np.sin(np.pi/4) if solid else 8*4*np.sin(np.pi/8)
    assert results.integral(1., measure=mesh.cell_measure(d)) == pytest.approx(3*area)


@pytest.mark.parametrize("axis", [True, -1, 0.0, (0, 1), 0])
def test_periodic_axis_rejects_invalid_or_noncoincident_seams(axis):
    with pytest.raises(ValueError, match="periodic_axis"):
        mesh.mapped_grid(axes=(np.arange(5),[0,1]), cell_type="triangle",
                         periodic_axis=axis, comm=MPI.COMM_SELF)


def test_seam_orientation_and_rejections():
    from agentfem.mesh.mapped import _grid_arrays
    theta = np.linspace(0., 2*np.pi, 9)
    for angles, sign in [(theta,1), (theta[::-1],-1)]:
        cells, x = _grid_arrays((angles,[0,1]),
            lambda p: np.vstack((np.cos(p[0]), np.sin(p[0]), p[1])),
            "triangle", 1, "alternate_i", periodic_axis=0)
        a,b,c = x[cells].transpose(1,0,2)
        assert np.all(sign*np.sum(a*np.cross(b-a,c-a),axis=1)>0)
        assert 0 in cells[-2:].ravel() and 8 in cells[-2:].ravel()
    for axes, kind, deg in [
        ((theta,theta),"quadrilateral",2), ((theta,)*3,"tetrahedron",1),
        ((theta[:3],theta),"triangle",1),
    ]:
        with pytest.raises(ValueError,match="periodic_axis"):
            mesh.mapped_grid(axes=axes, cell_type=kind, geometry_degree=deg,
                             periodic_axis=0, comm=MPI.COMM_SELF)
    with pytest.raises(ValueError, match="zero length"):
        mesh.mapped_grid(axes=(theta,[0,1]),mapping=lambda p: p*0.,
                         cell_type="triangle",periodic_axis=0,comm=MPI.COMM_SELF)


@pytest.mark.parametrize("diagonal,first", [
    ("00-11", [[0,3,4], [0,4,1]]), ("10-01", [[0,3,1], [1,3,4]])])
def test_triangle_grid_connectivity_preserves_orientation_and_vertex_numbers(diagonal, first):
    xy = np.array([(x,y) for x in [0.,.1,1.,3.] for y in [0.,1.,5.]])
    cells = mesh.triangle_grid_connectivity((4,3), diagonal=diagonal)
    np.testing.assert_array_equal(cells[:2],first)
    tri = xy[cells]
    a,b = tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]
    signed_area = (a[:,0]*b[:,1]-a[:,1]*b[:,0])/2
    assert (signed_area>0).all() and signed_area.sum() == pytest.approx(15.)
    np.testing.assert_array_equal(np.unique(cells),np.arange(12))


@pytest.mark.parametrize("dimension,cell_type,degree", [(2,"triangle",1), (2,"quadrilateral",1),
    (2,"quadrilateral",2), (3,"tetrahedron",1), (3,"hexahedron",1), (3,"hexahedron",2)])
def test_mapped_grid_recovers_affine_volume_and_centroid(dimension, cell_type, degree):
    axis = np.linspace(0, 1, 2*degree+1)
    scale = np.arange(2, 2+dimension)
    shift = np.arange(dimension)
    domain = mesh.mapped_grid(axes=(axis,)*dimension,
        mapping=lambda x: scale[:,None]*x+shift[:,None], cell_type=cell_type,
        geometry_degree=degree, comm=MPI.COMM_SELF)
    assert domain.geometry.cmaps[0].degree == degree
    measure = mesh.cell_measure(domain)
    assert results.integral(1.0, measure=measure) == pytest.approx(float(np.prod(scale)))
    # Test the public geometry map independently of its connectivity implementation.
    assert np.min(domain.geometry.x[:,:dimension],axis=0) == pytest.approx(shift)
    assert np.max(domain.geometry.x[:,:dimension],axis=0) == pytest.approx(shift+scale)


@pytest.mark.parametrize("dim,kind,degree", [(2, "quadrilateral", 1), (2, "quadrilateral", 2),
                                            (2, "triangle", 1), (3, "tetrahedron", 1),
                                            (3, "hexahedron", 1), (3, "hexahedron", 2)])
def test_cell_selection_precedes_mapping_and_subdivision(dim, kind, degree):
    # An L with unequal spans. Remove a full corner before the affine map.
    axis = np.array([0., 1., 3.]) if degree == 1 else np.array([0., .5, 1., 2., 3.])
    axes = (axis,) * 2 + ((np.linspace(2., 4., degree + 1),) if dim == 3 else ())

    def stretch(x):
        assert not np.any((x[0] > 1.) & (x[1] > 1.))
        return x * 2.

    domain = mesh.mapped_grid(axes=axes, cell_type=kind, geometry_degree=degree, mapping=stretch,
                              include=lambda x: (x[0] < 1.) | (x[1] < 1.))
    assert results.integral(1., measure=mesh.cell_measure(domain)) == pytest.approx(
        20. if dim == 2 else 80.)
    n = (len(axis)**2 - degree**2) * ((degree+1) if dim == 3 else 1)
    assert domain.geometry.index_map().size_global == n


@pytest.mark.parametrize("bad", [
    True, [0, 1], [True], [False, False], np.ma.array([True, True], mask=[False, True]),
])
def test_invalid_cell_masks_rejected_collectively(bad):
    with pytest.raises(ValueError, match="include"):
        mesh.mapped_grid(axes=([0., 1., 3.], [0., 1.]), cell_type="triangle",
                         include=lambda x: bad)


@pytest.mark.parametrize("axes,cell_type,degree", [
    (([0,1,1],[0,1]),'quadrilateral',1), (([0,1],[0,1]),'triangle',2),
    (([0,1],[0,1]),'hexahedron',1), (([0,float('nan')],[0,1]),'triangle',1),
])
def test_invalid_grid_is_rejected_before_backend(axes, cell_type, degree):
    with pytest.raises(ValueError):
        mesh.mapped_grid(axes=axes, cell_type=cell_type,geometry_degree=degree,comm=MPI.COMM_SELF)


@pytest.mark.parametrize("cell_type,degree", [("triangle",1), ("quadrilateral",1), ("quadrilateral",2)])
def test_embedded_surface_has_correct_area(cell_type, degree):
    axis = np.linspace(0., 1., 2*degree+1)
    domain = mesh.mapped_grid(axes=(axis,axis), cell_type=cell_type, geometry_degree=degree,
        mapping=lambda p: np.vstack((p, 2*p[0]-3*p[1])), comm=MPI.COMM_WORLD)
    assert (domain.topology.dim, domain.geometry.dim) == (2,3)
    assert results.integral(1., measure=mesh.cell_measure(domain), comm=MPI.COMM_WORLD) == pytest.approx(np.sqrt(14.))


@pytest.mark.parametrize("stations,length", [
    ([(2, 0), (0, 0), (0, 3), (2, 0)], 5 + np.sqrt(13)),
    ([(1, 0, 4), (1, 3, 0), (-2, 3, 0)], 8),
])
def test_polyline_preserves_bends_and_distinct_endpoints(stations, length):
    comm = MPI.COMM_WORLD
    line = mesh.polyline(stations if comm.rank == 0 else None, comm=comm)
    assert line.geometry.dim == len(stations[0])
    assert line.topology.index_map(0).size_global == len(stations)
    assert line.topology.index_map(1).size_global == len(stations) - 1
    assert results.integral(1., measure=mesh.cell_measure(line)) == pytest.approx(length)
    # Check adjacency in input IDs, independent of local mesh numbering.
    geom = line.geometry
    edges = geom.input_global_indices[geom.dofmaps[0]]
    np.testing.assert_array_equal(abs(edges[:, 1] - edges[:, 0]), 1)


@pytest.mark.parametrize("points", [
    [(0, 0)], [(0, 0), (0, 0)], [(0, 1), (np.nan, 1)], [(0,), (1,)],
])
def test_polyline_rejects_invalid_stations_collectively(points):
    with pytest.raises(ValueError, match="polyline"):
        mesh.polyline(points if MPI.COMM_WORLD.rank == 0 else None)


def test_from_arrays_checks_geometry_width():
    with pytest.raises(ValueError, match="width"):
        mesh.from_arrays(cells=np.array([[0,1,2]]), coordinates=np.array([[0.,0.],[1.,0.],[0.,1.]]),
                         cell_type="quadrilateral",comm=MPI.COMM_SELF)


def test_centroid_selection_preserves_narrow_sampling_band():
    domain=mesh.rectangle((0,0),(1,1),(2,2),comm=MPI.COMM_SELF)
    band=lambda x:(x[1]>.2)&(x[1]<.3)
    assert mesh.locate_cells(domain, band).size == 0
    selected=mesh.locate_cells(domain,band,by="centroid")
    assert selected.size == 2
    with pytest.raises(ValueError,match="vertices.*centroid"):
        mesh.locate_cells(domain,band,by="unknown")


@pytest.mark.parametrize("diagonal", ["10-01", "00-11"])
def test_rectangular_surface_is_collective_and_matches_explicit_mesh(diagonal):
    comm = MPI.COMM_WORLD
    domain = mesh.rectangular_surface((1., 2., -3.), (4., 7., -3.), (3, 2),
                                      diagonal=diagonal, comm=comm)
    xyz = np.array([(i, j, -3.) for i in (1., 2., 3., 4.) for j in (2., 4.5, 7.)])
    tri = mesh.triangle_grid_connectivity((4, 3), diagonal=diagonal)
    explicit = mesh.from_arrays(coordinates=xyz[:0] if comm.rank else xyz,
                                cells=tri[:0] if comm.rank else tri, cell_type="triangle", comm=comm)
    np.testing.assert_array_equal(domain.geometry.x, explicit.geometry.x)
    np.testing.assert_array_equal(domain.geometry.dofmaps[0], explicit.geometry.dofmaps[0])
    assert mesh.everywhere()(domain.geometry.x.T).all()
    assert results.integral(1., measure=mesh.cell_measure(domain)) == pytest.approx(15.)
    for counts in ((0, 1), (False, 2), (3.5, 1)):
        with pytest.raises(ValueError, match="cell counts"):
            mesh.rectangular_surface((0, 0, 0), (1, 1, 0), counts, comm=comm)
    with pytest.raises(ValueError, match="common Z"):
        mesh.rectangular_surface((0, 0, 0), (1, 1, 1), (1, 1), comm=comm)
