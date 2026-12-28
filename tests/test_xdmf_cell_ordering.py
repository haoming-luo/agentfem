# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent VTK XDMF interpolation checks, not a same-writer round trip."""

from types import SimpleNamespace

import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from agentfem import elements, results


@pytest.mark.parametrize("vector", [False, True])
def test_q8_keeps_exact_edge_nodes_across_frames(tmp_path, vector):
    import h5py
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 1, cell_type=mesh.CellType.quadrilateral)
    element = elements.quad8_displacement_element() if vector else elements.quad8_scalar_element()
    field = fem.Function(fem.functionspace(domain, element), name="U" if vector else "T")
    path = tmp_path / "q8.xdmf"
    with results.UnifiedXDMFTimeSeries(path, deformation_scale=0.) as writer:
        for t in (0., 1.):
            field.interpolate(lambda x, t=t: np.array([x[0]**2+t, x[1]]) if vector else x[0]**2+t)
            writer.write_fields(t, field)
    with h5py.File(path.with_suffix(".h5")) as store:
        assert store.attrs["vtk_cell_type"] == 23
        cells = store["Mesh/Topology"][:]
        assert cells.shape == (2, 8)
        for i, frame in enumerate(store["Frames"].values()):
            xyz = frame["Geometry"][:]
            assert len(xyz) == 13
            corner = xyz[cells[:, :4]]
            np.testing.assert_allclose(xyz[cells[:, 4:]], .5*(corner+np.roll(corner, -1, axis=1)),
                                       rtol=0., atol=8*np.finfo(float).eps)
            values = frame["Point"][field.name][:]
            np.testing.assert_allclose(values[:, 0] if vector else values, xyz[:, 0]**2+i, atol=1.e-13)
    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXdmfReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfPoints() == 13
    assert grid.GetCellType(0) == vtk.VTK_QUADRATIC_QUAD


@pytest.mark.parametrize(("dim", "degree"), [(2, 6), (3, 3)])
def test_tensor_subcells_keep_solver_nodes_and_cell_jumps(tmp_path, dim, degree):
    import h5py
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    domain = (mesh.create_unit_square(MPI.COMM_SELF, 2, 1, cell_type=mesh.CellType.quadrilateral)
              if dim == 2 else mesh.create_unit_cube(MPI.COMM_SELF, 2, 1, 1, cell_type=mesh.CellType.hexahedron))
    primary = fem.Function(fem.functionspace(domain, ("Lagrange", degree)), name="scalar")
    primary.interpolate(lambda x: x[0]**3 + x[1] + x[2])
    tag = fem.Function(fem.functionspace(domain, ("DG", 0)), name="Tag")
    tag.interpolate(lambda x: np.where(x[0] < .5, 2., 7.))
    path = results.write_unified_xdmf_series(tmp_path / "series.xdmf",
        (SimpleNamespace(solution=primary, load_factor=1.),), ((tag,),), deformation_scale=0.)
    reader = vtk.vtkXdmfReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    xyz = vtk_to_numpy(grid.GetPoints().GetData())
    assert len(xyz) == primary.x.array.size
    np.testing.assert_allclose(vtk_to_numpy(grid.GetPointData().GetArray("scalar")),
                               xyz[:, 0]**3 + xyz[:, 1] + xyz[:, 2], atol=1.e-6)
    assert grid.GetNumberOfCells() == 2 * degree**dim
    values = vtk_to_numpy(grid.GetCellData().GetArray("Tag"))
    # DOLFINx can parameterize an XY quad with normal -Z. Preserve the
    # orientation of its native reference axes, not an assumed screen normal.
    parent_points = domain.geometry.x[domain.geometry.dofmaps[0]]
    axes = [1, 2] if dim == 2 else [1, 2, 4]
    parent_sign = np.sign(np.linalg.det(np.stack(
        [parent_points[:, j, :dim]-parent_points[:, 0, :dim] for j in axes], axis=1)))
    measure = 0.
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        coords = vtk_to_numpy(cell.GetPoints().GetData())
        edges = [coords[j]-coords[0] for j in ([1, 3] if dim == 2 else [1, 3, 4])]
        determinant = np.linalg.det(np.asarray(edges)[:, :dim])
        assert determinant * parent_sign[i // degree**dim] > 0.
        measure += abs(determinant)
        assert values[i] == (2. if coords[:, 0].mean() < .5 else 7.)
    assert measure == pytest.approx(1., abs=1.e-6)
    with h5py.File(path.with_suffix(".h5")) as data:
        assert data["Mesh/SourceCellDofs"].shape == (2, (degree+1)**dim)
        np.testing.assert_array_equal(np.bincount(data["Mesh/VisualizationParentCell"][:]), [degree**dim]*2)


@pytest.mark.parametrize("cell_name", ["hexahedron", "tetrahedron"])
@pytest.mark.parametrize("degree", [1, 2])
def test_external_xdmf_reader_preserves_volume_cell_interpolation(tmp_path, cell_name, degree):
    vtk = pytest.importorskip("vtk")
    domain = mesh.create_unit_cube(MPI.COMM_SELF, 2, 2, 2,
                                  cell_type=getattr(mesh.CellType, cell_name))
    field = fem.Function(fem.functionspace(domain, ("Lagrange", degree, (3,))), name="U")
    field.interpolate(lambda x: .1 * x)
    path = results.write_unified_xdmf_series(
        tmp_path / "volume.xdmf", (SimpleNamespace(solution=field, load_factor=1.),),
        ((),), deformation_scale=0.)
    reader = vtk.vtkXdmfReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfCells() == domain.topology.index_map(3).size_local
    expected_nodes = {("hexahedron", 1): 8, ("hexahedron", 2): 27,
                      ("tetrahedron", 1): 4, ("tetrahedron", 2): 10}
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        assert cell.GetCellDimension() == 3
        assert cell.GetNumberOfPoints() == expected_nodes[cell_name, degree]
        corners = np.array([cell.GetPoints().GetPoint(j)
                            for j in range(8 if cell_name == "hexahedron" else 4)])
        for local in ([.2, .3, .1], [.1, .1, .7]):
            point = [0.] * 3
            weights = [0.] * cell.GetNumberOfPoints()
            cell.EvaluateLocation(vtk.reference(0), local, point, weights)
            r, s, t = local
            if cell_name == "hexahedron":
                basis = np.array([(1-r)*(1-s)*(1-t), r*(1-s)*(1-t), r*s*(1-t),
                                  (1-r)*s*(1-t), (1-r)*(1-s)*t, r*(1-s)*t,
                                  r*s*t, (1-r)*s*t])
            else:
                basis = np.array([1-r-s-t, r, s, t])
            np.testing.assert_allclose(point, basis @ corners, atol=2e-14)
            values = np.array([grid.GetPointData().GetArray("U").GetTuple(
                cell.GetPointId(j)) for j in range(cell.GetNumberOfPoints())])
            np.testing.assert_allclose(np.asarray(weights) @ values, .1*np.asarray(point),
                                       atol=2e-14)
