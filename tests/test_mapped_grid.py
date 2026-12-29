"""Physical invariants for general mapped meshes, independent of benchmark fixtures."""
import numpy as np
import pytest
from mpi4py import MPI
from agentfem import mesh, results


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
