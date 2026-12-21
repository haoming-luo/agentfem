# SPDX-License-Identifier: Apache-2.0
"""Actual XDMF/VTK round trips of arbitrary user-material state arrays."""
from hashlib import sha256
import os
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

pv = pytest.importorskip('pyvista')
from agentfem import results  # noqa: E402


def write_case(tmp_path, shape, center):
    domain = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, cell_type=mesh.CellType.quadrilateral)
    u = fem.Function(fem.functionspace(domain, ('Lagrange', 1, (2,))), name='Displacement')
    u.interpolate(lambda x: np.vstack((.1*x[0], .2*x[1])))
    family, degree = ('DG', 0) if center == 'Cell' else ('Lagrange', 1)
    field = fem.Function(fem.functionspace(domain, (family, degree, shape)), name='History')
    field.x.array[:] = np.arange(len(field.x.array), dtype=float)+1.
    path = results.write_unified_xdmf_series(tmp_path/'fields.xdmf',
        (SimpleNamespace(solution=u, load_factor=.25), SimpleNamespace(solution=u, load_factor=.5)),
        ((field,), (field,)), deformation_scale=0.)
    return path


@pytest.mark.parametrize('width', [1, 2, 3, 4, 6, 9, 12, 24])
@pytest.mark.parametrize('center', ['Cell', 'Node'])
def test_standard_writer_native_reader_and_surface(tmp_path, width, center, monkeypatch):
    from agentfem.results import inspection
    monkeypatch.setattr(inspection, "_read", lambda *a: pytest.fail("Loaded an entire display frame"))
    path = write_case(tmp_path, (width,), center)
    reader = pv.get_reader(path)  # independent reader, no AgentFEM repair
    for frame in (0, 1):
        reader.set_active_time_point(frame)
        grid = reader.read()
        count = grid.n_cells if center == 'Cell' else grid.n_points
        values = (grid.cell_data if center == 'Cell' else grid.point_data)['History']
        pick = results.probe_visualization(path, field="History", frame=frame - 2,
                                           **{"cell" if center == "Cell" else "node": count-1})
        assert pick["time"] == (.25, .5)[frame] and pick["frame"] == frame
        np.testing.assert_array_equal(pick["value"], values[-1])
        assert values.shape == ((count,) if width == 1 else (count, 3 if width == 2 else width))
        root = ET.parse(path)
        item = root.findall('.//Grid[@GridType="Uniform"]')[frame].find('Attribute[@Name="History"]/DataItem')
        filename, key = item.text.strip().rsplit(':', 1)
        with h5py.File(path.parent/filename) as handle:
            raw = handle[key][:]
            assert tuple(map(int, item.get('Dimensions').split())) == raw.shape
            np.testing.assert_array_equal(values.reshape(count, -1), raw.reshape(count, -1))
        warped = results.deform_visualization_frame(grid, 'U', reference_geometry=True)
        surface = warped.extract_surface(algorithm='dataset_surface')
        assert surface.n_cells == grid.n_cells == 4
        data = surface.cell_data if center == 'Cell' else surface.point_data
        scalar = np.asarray(data['History']).reshape(len(data['History']), -1)[:, 0]
        if os.environ.get('AGENTFEM_VIEWER_RENDER_TESTS') == '1':
            plotter = pv.Plotter(off_screen=True, window_size=(160, 120))
            try:
                plotter.add_mesh(surface, scalars=scalar, preference='cell' if center == 'Cell' else 'point')
                image = plotter.screenshot(return_img=True)
                assert image.std() > 1.
            finally:
                plotter.close()
    if width in (4, 6, 9, 12, 24):
        assert root.find('.//Attribute[@Name="History"]').get('AttributeType') == 'Matrix'


@pytest.mark.parametrize("corrupt", ["time", "shape", "tuple", "geometry", "duplicate"])
def test_direct_probe_rejects_inconsistent_saved_data(tmp_path, corrupt):
    path = write_case(tmp_path, (4,), "Cell")
    root = ET.parse(path)
    grid = root.findall(".//Grid[@GridType='Uniform']")[-1]
    field = grid.find('Attribute[@Name="History"]')
    if corrupt == "duplicate":
        grid.append(field)
    elif corrupt == "shape":
        field.find("DataItem").set("Dimensions", "3 1 4")
    elif corrupt == "time":
        grid.find("Time").set("Value", "9")
    else:
        with h5py.File(path.with_suffix(".h5"), "r+") as h5:
            key = "Geometry" if corrupt == "geometry" else "Cell/History"
            h5[f"Frames/0001/{key}"][0] = np.nan
    root.write(path)
    with pytest.raises(ValueError):
        results.probe_visualization(path, field="History", cell=0)


@pytest.mark.parametrize('width,kind', [(k, 'Matrix') for k in (4, 6, 9, 12, 24)] + [(4, 'Tensor')])
@pytest.mark.parametrize('center', ['Cell', 'Node'])
def test_legacy_matrix_is_read_without_editing_source(tmp_path, width, kind, center, monkeypatch):
    from agentfem.results import inspection
    path = write_case(tmp_path, (width,), center)
    tree = ET.parse(path)
    files = {path}
    for attribute in tree.findall('.//Attribute[@Name="History"]'):
        attribute.set('AttributeType', kind)
        item = attribute.find('DataItem')
        filename, key = item.text.strip().rsplit(':', 1)
        hdf = path.parent/filename
        files.add(hdf)
        with h5py.File(hdf, 'r+') as handle:
            values = handle[key][:].reshape(-1, width)
            del handle[key]
            handle.create_dataset(key, data=values)
        item.set('Dimensions', f'{len(values)} {width}')
    tree.write(path)
    before = {p: sha256(p.read_bytes()).hexdigest() for p in files}
    for frame in (0, 1, -1):
        grid = results.read_visualization_frame(path, frame=frame)
        data = grid.cell_data if center == 'Cell' else grid.point_data
        count = grid.n_cells if center == 'Cell' else grid.n_points
        assert data['History'].shape == (count, width)
        item = tree.findall('.//Attribute[@Name="History"]/DataItem')[frame]
        filename, key = item.text.strip().rsplit(':', 1)
        with h5py.File(path.parent/filename) as handle:
            np.testing.assert_array_equal(data['History'], handle[key][:])
        with monkeypatch.context() as check:
            check.setattr(inspection, "_read", lambda *a: pytest.fail("Unexpected VTK fallback"))
            pick = results.probe_visualization(path, frame=frame, field="History",
                                               **{"cell" if center == "Cell" else "node": 0})
            np.testing.assert_array_equal(pick["value"], data["History"][0])
        assert grid.extract_surface(algorithm='dataset_surface').n_cells == 4
    assert before == {p: sha256(p.read_bytes()).hexdigest() for p in files}


def test_real_tensor_keeps_tensor_semantics(tmp_path):
    path = write_case(tmp_path, (3, 3), 'Cell')
    assert ET.parse(path).find('.//Attribute[@Name="History"]').get('AttributeType') == 'Tensor'
    grid = results.read_visualization_frame(path)
    assert grid.cell_data['History'].shape == (4, 9)
    assert grid.cell_data.GetArray('History').GetComponentName(1) == 'XY'


def test_legacy_matrix_rejects_inconsistent_dimensions(tmp_path):
    path = write_case(tmp_path, (24,), 'Cell')
    tree = ET.parse(path)
    tree.find('.//Attribute[@Name="History"]/DataItem').set('Dimensions', '4 23')
    tree.write(path)
    with pytest.raises(ValueError, match='dimensions disagree'):
        results.read_visualization_frame(path)


@pytest.mark.parametrize('width', [2, 6, 9, 24])
def test_composite_writer_preserves_arbitrary_state_shape(tmp_path, width, monkeypatch):
    from agentfem.results import inspection
    from test_composite_tet_workflow import build
    from agentfem.results._composite_tet import CompositeTetTimeSeries

    primary = build().state.u.value
    domain = primary.function_space.mesh
    field = fem.Function(fem.functionspace(domain, ('DG', 0, (width,))), name='History')
    field.x.array[:] = np.tile(np.arange(width)+1., len(field.x.array)//width)
    path = tmp_path/'composite.xdmf'
    with CompositeTetTimeSeries(path, primary) as writer:
        writer.write_fields(0., primary, field)
    grid = pv.read(path)
    assert grid.n_cells == 72
    monkeypatch.setattr(inspection, "_read", lambda *a: pytest.fail("Loaded an entire frame"))
    probe = results.probe_visualization(path, field="History", cell=71)
    np.testing.assert_array_equal(probe["value"], grid.cell_data["History"][71])
    node = results.probe_visualization(path, field="U", node=0)
    np.testing.assert_array_equal(node["value"], grid.point_data["U"][0])
    assert grid.cell_data['History'].shape == (72, 3 if width == 2 else width)
    np.testing.assert_array_equal(grid.cell_data['History'][:, :width], np.tile(np.arange(width)+1., (72, 1)))
    assert grid.extract_surface(algorithm='dataset_surface').n_cells > 0
